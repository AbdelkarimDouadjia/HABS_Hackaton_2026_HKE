"""Build the jury figures from committed JSON sources only.

Usage: python make_figures.py [--out DIR]

Every plotted number is parsed from a source file listed in SOURCES below. The script writes:

| Output | Content |
|---|---|
| `fig{1..4}_*.png` (300 dpi), `.pdf`, `.svg` | the figures |
| `FIGURE_VALUES.json` | every number used, with its source key; the paper and slide builders read this file, so no number is typed by hand |
| `SOURCES.json` | input path, sha256 of the raw bytes, and whether the file is tracked at git HEAD |

The E27C successor is optional. If `research/arena/challenger_a/e27c/E27C_RESULTS_FOR_JURY.json` exists, its
`contrasts` are plotted; otherwise the figure shows an explicit "frozen, not yet executed" state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
CA = "research/arena/challenger_a"
SOURCES = {
    "evidence": "physiotrust/evidence.json",
    "ledger_main": "EMPIRICAL_SUPREMACY_ACCEPTANCE.json",
    "e22": f"{CA}/E22_RESULTS.json",
    "e23c_L": f"{CA}/e23c/E23C_PART_L_RESULTS.json",
    "e23c_M": f"{CA}/e23c/E23C_PART_M_RESULTS.json",
    "e24c_L": f"{CA}/e24c/E24C_PART_L_RESULTS.json",
    "e24c_M": f"{CA}/e24c/mounted/physiotrust_e24c_study.json",
    "e24c_M_score": f"{CA}/e24c/mounted/SCORE_E24C.json",
    "e25c_L": f"{CA}/e25c/E25C_PART_L_RESULTS.json",
    "math": f"{CA}/ascent/math/DECISION_MATH_RESULTS.json",
    "duration": f"{CA}/final/feasibility/DURATION_AUDIT_E26.json",
}
OPTIONAL = {"e27c": f"{CA}/e27c/E27C_RESULTS_FOR_JURY.json",
            "e27c_receipt": f"{CA}/e27c/mounted/physiotrust_e27c_study.json",   # aggregates only (decision accounting)
            "e28c": f"{CA}/e28c/E28C_RESULTS_FOR_JURY.json",                    # optional: shown as "not yet run" if absent
            "e29c": f"{CA}/e29c/E29C_SUMMARY.json",                             # optional: shown as "not yet run" if absent
            "e30c": f"{CA}/e30c/E30C_RESULTS_FOR_JURY.json",                    # optional: shown as "not yet run" if absent
            "regret": f"{CA}/dominion/E30C_REGRET_ANALYSIS.json",               # descriptive, from the E30C receipt
            "dyn": f"{CA}/physio_dynamics/DYNAMICS_RESULTS.json",               # local Day-1, exploratory (pre-onset)
            "slope": f"{CA}/physio_dynamics/SLOPE_DIAG.json",                   # post-hoc, no shuffle control
            "mdiag": f"{CA}/physio_dynamics/MEDIAN_DIAG.json",                  # training-side diagnostic, exploratory
            "ndec": f"{CA}/nexus_decision/NEXUS_DECISION_RESULTS.json"}         # decision-value test, local Day-1, exploratory

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "light": "#D9D9D9"}
MARGIN = 0.01


def _fonts():
    for name in ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "NotoSans-Italic.ttf"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    fam = "Noto Sans" if any(f.name == "Noto Sans" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": [fam, "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.dpi": 100, "savefig.dpi": 300,
    })
    return fam


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tracked(rel: str) -> bool:
    r = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True)
    return r.returncode == 0


def load():
    data, meta = {}, {}
    for k, rel in {**SOURCES, **OPTIONAL}.items():
        p = REPO / rel
        if not p.exists():
            if k in OPTIONAL:
                meta[k] = {"path": rel, "present": False}
                continue
            raise FileNotFoundError(rel)
        data[k] = json.loads(p.read_text(encoding="utf-8"))
        meta[k] = {"path": rel, "present": True, "sha256": _sha(p), "tracked_at_HEAD": _tracked(rel)}
    return data, meta


def ci(d):
    """(mean, lo, hi) from {'mean','ci95'} or [mean, lo, hi] or [mean, [lo, hi]]."""
    if isinstance(d, dict):
        return float(d["mean"]), float(d["ci95"][0]), float(d["ci95"][1])
    if len(d) == 3:
        return float(d[0]), float(d[1]), float(d[2])
    return float(d[0]), float(d[1][0]), float(d[1][1])


def collect(D):
    """All numbers used anywhere in the jury package, keyed, each with its source."""
    ev = {c["id"]: c for c in D["evidence"]["claims"]}
    V = {}

    def put(key, value, src):
        V[key] = {"value": value, "source": src}

    # Part I: measurement validity
    e13 = ev["HABS-E13-IDENTIFIABILITY"]
    put("e13_resp_cov90_by_gain", e13["H2"]["resp_amp_cov90_by_gain"],
        "physiotrust/evidence.json:HABS-E13-IDENTIFIABILITY.H2.resp_amp_cov90_by_gain")
    put("e13_groups", {k: len(v) for k, v in e13["H3"]["groups"].items()},
        "physiotrust/evidence.json:HABS-E13-IDENTIFIABILITY.H3.groups")
    put("e13_ids_queries", [e13["ids"], e13["queries"]], "physiotrust/evidence.json:HABS-E13-IDENTIFIABILITY.ids/queries")
    e16 = ev["HABS-E16-SPLIT-CONFORMAL"]
    put("e16_levels90", e16["levels"]["90"], "physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.levels.90")
    put("e16_labels", {k: e16[k] for k in ("H1", "H2a", "H2b", "H2c")},
        "physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.H1..H2c")
    put("e16_isc_change", e16["isc_rel_change_split_vs_cf_90"],
        "physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.isc_rel_change_split_vs_cf_90")
    put("e16_sessions_queries", [e16["sessions"], e16["queries"]], "physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL")
    put("e16_run", e16["workflow_run"], "physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.workflow_run")
    e19 = D["ledger_main"]["mounted_executions"]["E19"]
    src19 = "EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19"
    for k in ("session_fraction_ge80_rate", "session_fraction_ci95", "finite_query_availability", "sessions", "queries",
              "useful_and_covered_rate", "useful_and_covered_rate_participant_balanced", "width_ratio_vs_stage_a_cf",
              "stage_c_adaptive_usable_support", "stage_c_fixed_k10_usable_support", "stage_c_adaptive_late_isc",
              "stage_c_fixed_k5_late_isc", "workflow_run_id", "device_reported", "receipt_sha256", "elapsed_seconds",
              "primary_e19_status", "worst_modality_cov"):
        put(f"e19_{k}", e19[k], f"{src19}.{k}")
    put("e19_slot_reduction", 1 - e19["stage_c_adaptive_usable_support"] / e19["stage_c_fixed_k10_usable_support"],
        f"derived: 1 - {src19}.stage_c_adaptive_usable_support / stage_c_fixed_k10_usable_support")
    e20 = D["ledger_main"]["mounted_executions"]["E20"]
    src20 = "EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E20"
    put("e20_t3_minus_t2", ci(e20["t3_minus_t2"]), f"{src20}.t3_minus_t2")
    put("e20_status", e20["primary_e20_status"], f"{src20}.primary_e20_status")
    put("e20_pairs", e20["untied_fold_matched_pairs"], f"{src20}.untied_fold_matched_pairs")
    put("e20_run", e20["workflow_run_id"], f"{src20}.workflow_run_id")
    b5 = ev["REL-H100-B5"]["intervals"]["90"]
    put("b5_isc", b5["interval_score"], "physiotrust/evidence.json:REL-H100-B5.intervals.90.interval_score")
    put("b5_cov_personal", [b5["coverage"]["personal"], *b5["coverage_ci95_personal"]],
        "physiotrust/evidence.json:REL-H100-B5.intervals.90.coverage")
    put("b5_gain_global_pct", b5["gains"]["global"]["percent"], "physiotrust/evidence.json:REL-H100-B5.intervals.90.gains.global")
    e17 = ev["HABS-E17-INFORMATION-TIME"]["prefix"]["PREPROCESSED"]
    put("e17_prefix", [e17["calibration_rows_compared"], e17["calibration_rows_differing"]],
        "physiotrust/evidence.json:HABS-E17-INFORMATION-TIME.prefix.PREPROCESSED")

    # Part II: individuality
    e15 = ev["HABS-E15-INDIVIDUAL-PERSISTENCE"]["targets"]
    e18 = ev["HABS-E18-INDIVIDUAL-REACTIVITY"]["targets"]
    put("e15_e18_targets", {t: {"rho_cd": e15[t]["rho_cd"], "rho_cd_ci95": e15[t]["rho_cd_ci95"],
                                "rho_react": e18[t]["rho_react"], "rho_react_ci95": e18[t]["rho_react_ci95"],
                                "h1_pass": e18[t]["h1_pass"], "people": e15[t]["people_both_days"]} for t in e15},
        "physiotrust/evidence.json:HABS-E15-INDIVIDUAL-PERSISTENCE.targets + HABS-E18-INDIVIDUAL-REACTIVITY.targets")
    # frozen H1 decision (permutation test against a within-cohort wrong-donor null), not CI-excludes-zero
    h1 = ev["HABS-E15-INDIVIDUAL-PERSISTENCE"]["H1"]
    put("e15_H1_targets", h1.split(":", 1)[1].split(",") if h1.startswith("person_stable_signal:") else [],
        "physiotrust/evidence.json:HABS-E15-INDIVIDUAL-PERSISTENCE.H1")
    put("e18_level_minus_react", [ev["HABS-E18-INDIVIDUAL-REACTIVITY"]["H2_delta"]["delta"],
                                  *ev["HABS-E18-INDIVIDUAL-REACTIVITY"]["H2_delta"]["delta_ci95"]],
        "physiotrust/evidence.json:HABS-E18-INDIVIDUAL-REACTIVITY.H2_delta")
    sc = D["e24c_L"]["e23c_scale_challenge"]
    for k in ("TASTE_vs_T0", "SCALE_ROLL_vs_T0", "SCALE_SUP_vs_T0", "TASTE_vs_SCALE_ROLL"):
        put(f"e24cL_dd_{k}", ci(sc["contrasts"][k]), f"{CA}/e24c/E24C_PART_L_RESULTS.json:e23c_scale_challenge.contrasts.{k}")
    put("e24cL_dd_n", [sc["dd"]["untied_quadruples"], sc["dd"]["n_participants"]],
        f"{CA}/e24c/E24C_PART_L_RESULTS.json:e23c_scale_challenge.dd")
    cL = D["e24c_L"]["analysis"]["contrasts"]
    for k in ("T_vs_REF:acc", "T_vs_REF:ll_reduction", "B2_vs_B1:acc", "B2_vs_B1:ll_reduction"):
        put(f"e24cL_{k}", ci(cL[k]), f"{CA}/e24c/E24C_PART_L_RESULTS.json:analysis.contrasts.{k}")
    put("e24cL_label", D["e24c_L"]["decision"]["label"], f"{CA}/e24c/E24C_PART_L_RESULTS.json:decision.label")
    c5 = D["e25c_L"]["analysis"]["contrasts"]
    for k in ("RC_vs_R0:acc", "RC_vs_R0:ll_reduction", "RT_vs_RC:acc", "RT_vs_RC:ll_reduction",
              "RT_vs_RC:decision_loss_reduction", "RT_vs_NT:acc", "RT_vs_NT:ll_reduction"):
        put(f"e25c_{k}", ci(c5[k]), f"{CA}/e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.{k}")
    put("e25c_label", D["e25c_L"]["decision"]["label"], f"{CA}/e25c/E25C_PART_L_RESULTS.json:decision.label")
    put("e25c_decision_changes", D["e25c_L"]["analysis"]["decision_changes"],
        f"{CA}/e25c/E25C_PART_L_RESULTS.json:analysis.decision_changes")
    m = D["math"]
    put("math_witness", m["witness"], f"{CA}/ascent/math/DECISION_MATH_RESULTS.json:witness")
    put("math_check", m["e25c_aggregate_check"], f"{CA}/ascent/math/DECISION_MATH_RESULTS.json:e25c_aggregate_check")
    put("math_dl", m["e25c_decision_loss_and_coverage"],
        f"{CA}/ascent/math/DECISION_MATH_RESULTS.json:e25c_decision_loss_and_coverage")

    # Part III: incremental value of physiology
    put("e22_T1C_minus_T0C", ci(D["e22"]["primary_person_disjoint_5fold"]["contrasts"]["T1C_minus_T0C"]),
        f"{CA}/E22_RESULTS.json:primary_person_disjoint_5fold.contrasts.T1C_minus_T0C")
    put("e23cM_T1DC_minus_T0DC", ci(D["e23c_M"]["analysis"]["dd"]["contrasts"]["T1DC_minus_T0DC"]),
        f"{CA}/e23c/E23C_PART_M_RESULTS.json:analysis.dd.contrasts.T1DC_minus_T0DC")
    put("e23cM_TASTE_minus_T0", ci(D["e23c_M"]["analysis"]["dd"]["contrasts"]["TASTE_minus_T0"]),
        f"{CA}/e23c/E23C_PART_M_RESULTS.json:analysis.dd.contrasts.TASTE_minus_T0")
    put("e23cL_TASTE_minus_T0", ci(D["e23c_L"]["analysis"]["dd"]["contrasts"]["TASTE_minus_T0"]),
        f"{CA}/e23c/E23C_PART_L_RESULTS.json:analysis.dd.contrasts.TASTE_minus_T0")
    put("e22_n", {k: D["e22"]["primary_person_disjoint_5fold"].get(k) for k in ("untied_fold_matched_pairs", "n_participants", "n_videos")},
        f"{CA}/E22_RESULTS.json:primary_person_disjoint_5fold")
    sM = D["e24c_M_score"]["primary"]
    for k in ("PH1_vs_T:acc", "T_vs_REF:acc", "PH1_vs_T:ll_reduction"):
        put(f"e24cM_{k}", ci(sM[k]), f"{CA}/e24c/mounted/SCORE_E24C.json:primary.{k}")
    aM = D["e24c_M"]["E24C"]["analysis"]
    put("e24cM_PH0_vs_REF:acc", ci(aM["contrasts"]["PH0_vs_REF:acc"]),
        f"{CA}/e24c/mounted/physiotrust_e24c_study.json:E24C.analysis.contrasts.PH0_vs_REF:acc")
    put("e24cM_design", aM["design"], f"{CA}/e24c/mounted/physiotrust_e24c_study.json:E24C.analysis.design")
    put("e24cM_label", D["e24c_M"]["E24C"]["decisions"]["label"],
        f"{CA}/e24c/mounted/physiotrust_e24c_study.json:E24C.decisions.label")
    put("e24cM_scorer_status", D["e24c_M_score"]["status"], f"{CA}/e24c/mounted/SCORE_E24C.json:status")
    du = D["duration"]
    src = f"{CA}/final/feasibility/DURATION_AUDIT_E26.json"
    for k in ("C_physical_annotation_s", "B_declared_duration_s", "share_valid_ECG_with_ge2_beats_every_bin",
              "breath_peaks_in_D20", "beats_in_D20", "aligned_trials", "recordings_audited", "eye_access_violations",
              "F_quality_valid_share_on_D20", "F_all_three_valid_share", "count_by_threshold_on_C_minus_guard"):
        put(f"dur_{k}", du[k], f"{src}:{k}")
    put("dur_e26c_eligible", du["e26c_freeze_eligible_trials (D26>=12)"], f"{src}:e26c_freeze_eligible_trials (D26>=12)")
    put("dur_pair_support", du["pair_support"], f"{src}:pair_support")
    put("dur_by_cohort_day", {k: v["aligned"] for k, v in du["by_cohort_day"].items()}, f"{src}:by_cohort_day")
    if "e27c" in D:
        put("e27c", D["e27c"], OPTIONAL["e27c"])
    else:
        put("e27c", None, f"{OPTIONAL['e27c']} (absent: not yet executed)")
    if "e27c_receipt" in D:
        pf = D["e27c_receipt"]["E27C"]["analysis"]["populations"]["full"]
        src27 = f"{OPTIONAL['e27c_receipt']}:E27C.analysis.populations.full"
        put("e27c_decision_loss", pf["decision_loss"], src27 + ".decision_loss")
        put("e27c_channels_P_vs_T", pf["channels"]["P_vs_T"], src27 + ".channels.P_vs_T")
        put("e27c_abstain_cost", D["e27c_receipt"]["E27C"]["analysis"]["frozen"]["abstain_cost"],
            f"{OPTIONAL['e27c_receipt']}:E27C.analysis.frozen.abstain_cost")
    else:
        put("e27c_decision_loss", None, f"{OPTIONAL['e27c_receipt']} (absent)")
        put("e27c_channels_P_vs_T", None, f"{OPTIONAL['e27c_receipt']} (absent)")
    for k in ("e28c", "e29c", "e30c"):
        # Optional later campaigns: their files are passed through as given; nothing is computed or invented here.
        put(k, D.get(k), OPTIONAL[k] if k in D else f"{OPTIONAL[k]} (absent: not yet run)")
    if "regret" in D:
        rg = D["regret"]
        for x in rg["arms"]:
            for e in rg["conditions"]:
                put(f"regret_mae_{x}_{e}", rg["table"][x]["mae"][e], f"{OPTIONAL['regret']}:table.{x}.mae.{e}")
            put(f"regret_max_{x}", rg["table"][x]["max_regret"], f"{OPTIONAL['regret']}:table.{x}.max_regret")
            put(f"regret_worst_mae_{x}", rg["table"][x]["worst_mae"], f"{OPTIONAL['regret']}:table.{x}.worst_mae")
    # PHYSIO-DYNAMICS (pre-onset physiology, local Day-1, exploratory): passed through from the result files
    if "dyn" in D:
        d = D["dyn"]
        put("dyn_A2", [d["vs_M18@5"]["A2"]["rel_gain"], *d["vs_M18@5"]["A2"]["rel_gain_ci95"]],
            f"{OPTIONAL['dyn']}:vs_M18@5.A2.rel_gain(_ci95)")
        put("dyn_label", d["decision"]["label"], f"{OPTIONAL['dyn']}:decision.label")
        put("dyn_n", [d["participants"], d["queries"]], f"{OPTIONAL['dyn']}:participants/queries")
    if "slope" in D:
        x = D["slope"]["vs_M18@5"]["D2"]
        put("slope_D2", [x["rel_gain"], *x["rel_gain_ci95"]], f"{OPTIONAL['slope']}:vs_M18@5.D2.rel_gain(_ci95)")
    if "mdiag" in D:
        m = D["mdiag"]
        put("mdiag_label", m["decision"], f"{OPTIONAL['mdiag']}:decision")
        put("mdiag_C1", [m["vs_Z0"]["C1"]["rel_gain"], *m["vs_Z0"]["C1"]["rel_gain_ci95"]],
            f"{OPTIONAL['mdiag']}:vs_Z0.C1.rel_gain(_ci95)")
        put("mdiag_integrity", m["integrity"]["decision"], f"{OPTIONAL['mdiag']}:integrity.decision")
    if "ndec" in D:
        n, src = D["ndec"], OPTIONAL["ndec"]
        rk = n["risk"]
        put("ndec_label", n["decision"], f"{src}:decision")
        put("ndec_point_risk", rk["held"]["POINT"]["risk"], f"{src}:risk.held.POINT.risk")
        put("ndec_review", [rk["nexus_vs_ref"]["review"]["diff"], *rk["nexus_vs_ref"]["review"]["ci95"]],
            f"{src}:risk.nexus_vs_ref.review(diff, ci95)")
        put("ndec_held", {p: [v["action"], v["risk"], v["half_width"]] for p, v in rk["held"].items()},
            f"{src}:risk.held.*.(action, risk, half_width)")
        put("ndec_act", {p: [v["action"], v["risk"]] for p, v in n["action"]["held"].items()},
            f"{src}:action.held.*.(action, risk)")
        put("ndec_shuf_action", [rk["nexus_vs_shuf"]["action"]["diff"], *rk["nexus_vs_shuf"]["action"]["ci95"]],
            f"{src}:risk.nexus_vs_shuf.action(diff, ci95)")
    fz = REPO / "physiotrust/FREEZE_E27C.md"
    put("e27c_freeze", {"present": fz.exists(),
                        "lf_sha256": hashlib.sha256(fz.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if fz.exists() else None,
                        "tracked_at_HEAD": _tracked("physiotrust/FREEZE_E27C.md") if fz.exists() else False},
        "physiotrust/FREEZE_E27C.md (presence check at build time)")
    return V


def _save(fig, out: Path, stem: str):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.04,
                    metadata=None if ext == "png" else {"Title": stem})
    plt.close(fig)


def _panel(ax, letter):
    ax.set_title(f"{letter}   {ax.get_title(loc='left')}", loc="left")


def fig1(V, out):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1.05, 1.15, 1.1], "wspace": 0.55})
    # (a) E13 respiration-amplitude coverage under synthetic gain
    ax = axs[0]
    g = V["e13_resp_cov90_by_gain"]["value"]
    gains = sorted(g, key=float)
    x = [float(k) for k in gains]
    ax.plot(x, [g[k]["BASE"] for k in gains], "o-", color=OI["verm"], ms=4, lw=1.2, label="gain-unaware")
    ax.plot(x, [g[k]["MAF_ENV"] for k in gains], "s-", color=OI["blue"], ms=4, lw=1.2, label="declared gain range")
    ax.axhline(0.9, color=OI["grey"], ls="--", lw=0.8)
    ax.text(2.0, 0.885, "nominal 0.90", color=OI["grey"], fontsize=7.5, va="top", ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("synthetic amplifier gain (×)")
    ax.set_ylabel("90% interval coverage")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("Gain shifts coverage (E13)", loc="left")
    ax.legend(frameon=False, loc="lower center", handlelength=1.4)
    _panel(ax, "a")
    # (b) E16 marginal vs joint coverage
    ax = axs[1]
    L = V["e16_levels90"]["value"]
    arms = [("CF", "cross-\nfitted"), ("SPLIT_SUB", "split\n(sub)"), ("SPLIT_POOLED", "split\n(pooled)"),
            ("MAX_SCORE", "max-\nscore")]
    for i, (k, lab) in enumerate(arms):
        m, (lo, hi) = L[k]["cov"], L[k]["cov_ci95"]
        ax.errorbar(i - 0.13, m, yerr=[[m - lo], [hi - m]], fmt="o", mfc="white", mec=OI["blue"], ecolor=OI["blue"],
                    ms=4.5, lw=1, capsize=0, label="marginal" if i == 0 else None)
        j, (jl, jh) = L[k]["joint"], L[k]["joint_ci95"]
        ax.errorbar(i + 0.13, j, yerr=[[j - jl], [jh - j]], fmt="o", color=OI["verm"], ms=4.5, lw=1, capsize=0,
                    label="joint" if i == 0 else None)
    ax.axhline(0.9, color=OI["grey"], ls="--", lw=0.8)
    ax.set_xticks(range(len(arms)), [a[1] for a in arms])
    ax.set_ylabel("coverage at nominal 0.90")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Marginal ≠ joint (E16)", loc="left")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.62), handlelength=1.0)
    _panel(ax, "b")
    # (c) E19 session-level assurance
    ax = axs[2]
    m = V["e19_session_fraction_ge80_rate"]["value"]
    lo, hi = V["e19_session_fraction_ci95"]["value"]
    fa = V["e19_finite_query_availability"]["value"]
    ax.errorbar([m], [1], xerr=[[m - lo], [hi - m]], fmt="o", color=OI["green"], ms=6, lw=1.6, capsize=3)
    ax.plot([0.85, 0.85], [0.7, 1.3], color=OI["black"], lw=1)
    ax.text(0.848, 1.36, "required lower\nbound 0.85", fontsize=7.5, ha="right", va="bottom")
    ax.barh([0], [fa], color=OI["green"], alpha=0.35, height=0.42)
    ax.plot([0.70, 0.70], [-0.3, 0.3], color=OI["black"], lw=1)
    ax.text(0.695, -0.36, "required 0.70", fontsize=7.5, ha="right", va="top")
    ax.set_yticks([0, 1], ["queries with\nfinite intervals", "sessions with\n≥80% jointly\ncovered"])
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(-0.75, 1.85)
    ax.set_xlabel("proportion")
    ax.set_title("Session assurance (E19)", loc="left")
    ax.text(m, 0.72, f"{m:.3f} [{lo:.3f}, {hi:.3f}]", fontsize=7.5, ha="center", va="top", color=OI["green"])
    ax.text(fa - 0.01, 0, f"{fa:.2f}", fontsize=7.5, ha="right", va="center")
    _panel(ax, "c")
    _save(fig, out, "fig1_measurement_assurance")


def fig2(V, out):
    fig = plt.figure(figsize=(7.0, 4.3))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42, width_ratios=[1.15, 1])
    # (a) levels persist, reactivity does not (E15 vs E18)
    ax = fig.add_subplot(gs[0, 0])
    T = V["e15_e18_targets"]["value"]
    names = list(T)
    short = {"clean_0_1_relative": "EEG 0-1 rel.", "clean_2_2_relative": "EEG 2-2 rel.", "clean_1_3_relative": "EEG 1-3 rel.",
             "clean_2_2_change": "EEG 2-2 change", "heart_rate_change": "HR change", "rr_mad": "RR MAD",
             "eda_rise": "EDA rise", "eda_late_change": "EDA late", "resp_log_amplitude": "resp. log amp.",
             "resp_late_amp_ratio": "resp. late ratio"}
    y = np.arange(len(names))[::-1]
    for yi, t in zip(y, names):
        a = T[t]
        ax.errorbar(a["rho_cd"], yi + 0.14, xerr=[[a["rho_cd"] - a["rho_cd_ci95"][0]], [a["rho_cd_ci95"][1] - a["rho_cd"]]],
                    fmt="o", color=OI["blue"], ms=3.5, lw=0.9, label="level (E15)" if yi == y[0] else None)
        ax.errorbar(a["rho_react"], yi - 0.14, xerr=[[a["rho_react"] - a["rho_react_ci95"][0]],
                                                     [a["rho_react_ci95"][1] - a["rho_react"]]],
                    fmt="s", color=OI["orange"], ms=3.2, lw=0.9, label="slope (E18)" if yi == y[0] else None)
    ax.axvline(0, color=OI["grey"], lw=0.7)
    ax.set_yticks(y, [str(short.get(n, n)) for n in names])
    ax.set_xlabel("Day-1 → Day-2 correlation (ρ)")
    ax.set_xlim(-1.05, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_title("Levels persist; reactivity does not", loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, borderpad=0.1, fontsize=7)
    _panel(ax, "a")
    # (b) scale confounding of DD gains
    ax = fig.add_subplot(gs[0, 1])
    rows = [("TASTE − T0", "e24cL_dd_TASTE_vs_T0", OI["blue"]),
            ("personal slope (rolling) − T0", "e24cL_dd_SCALE_ROLL_vs_T0", OI["purple"]),
            ("personal slope (supervised) − T0", "e24cL_dd_SCALE_SUP_vs_T0", OI["purple"])]
    for i, (lab, k, c) in enumerate(rows):
        m, lo, hi = V[k]["value"]
        ax.errorbar(100 * m, -i, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", color=c, ms=4.5, lw=1.1, capsize=0)
    ax.axvline(0, color=OI["grey"], lw=0.7)
    ax.set_yticks([0, -1, -2], ["theme history\n(TASTE)", "rating slope\n(rolling)", "rating slope\n(supervised)"])
    ax.set_ylim(-2.6, 0.6)
    ax.set_xlabel("double-difference concordance gain vs T0\n(percentage points)")
    ax.set_title("A rating slope mimics 'interaction'", loc="left")
    _panel(ax, "b")
    # (c) confidence vs ordering
    ax = fig.add_subplot(gs[1, 0])
    rows = [("numeric slope\nB2 − B1 (E24C)", "e24cL_B2_vs_B1:acc", "e24cL_B2_vs_B1:ll_reduction"),
            ("consistency-only\nRC − R0 (E25C)", "e25c_RC_vs_R0:acc", "e25c_RC_vs_R0:ll_reduction"),
            ("ordinal theme history\nRT − RC (E25C)", "e25c_RT_vs_RC:acc", "e25c_RT_vs_RC:ll_reduction")]
    for i, (lab, ka, kl) in enumerate(rows):
        for off, k, c, mk, lb in ((0.15, ka, OI["verm"], "o", "Δ ordering accuracy"),
                                  (-0.15, kl, OI["blue"], "s", "Δ log-loss reduction")):
            m, lo, hi = V[k]["value"]
            ax.errorbar(100 * m, -i + off, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt=mk, color=c, ms=4, lw=1,
                        capsize=0, label=lb if i == 0 else None)
    ax.axvline(0, color=OI["grey"], lw=0.7)
    ax.axvspan(-100 * MARGIN, 100 * MARGIN, color=OI["light"], alpha=0.5, lw=0)
    ax.set_yticks([0, -1, -2], [r[0] for r in rows])
    ax.set_ylim(-2.6, 0.75)
    ax.set_xlabel("contrast (percentage points); grey = ±1 pt margin")
    ax.set_title("Confidence can improve without reordering", loc="left")
    ax.legend(frameon=False, loc="upper right", handlelength=1.0, borderpad=0.1, fontsize=7.5)
    _panel(ax, "c")
    # (d) decision-change decomposition of RT - RC
    sub = gs[1, 1].subgridspec(1, 2, width_ratios=[2.1, 1], wspace=0.8)
    ax = fig.add_subplot(sub[0, 0])
    dc = V["e25c_decision_changes"]["value"]
    mc = V["math_check"]["value"]
    corr, inc = 100 * dc["correct_changes_share"], 100 * dc["incorrect_changes_share"]
    vals = [corr, -inc, corr - inc]
    ax.bar([0, 1, 2], vals, color=[OI["green"], OI["verm"], OI["black"]], width=0.62)
    for xx, v in enumerate(vals):
        ax.text(xx, v + (0.12 if v >= 0 else -0.12), f"{v:+.2f}".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=7.5)
    ax.axhline(0, color=OI["grey"], lw=0.7)
    ax.set_xticks([0, 1, 2], ["to\ncorrect", "to\nwrong", "net"], fontsize=7.5)
    ax.set_ylim(-3.9, 4.6)
    ax.set_ylabel("% of pairs reordered")
    ax.set_title(f"RT − RC reorders {100 * dc['share_pairs_ordering_changed']:.1f}% of pairs", loc="left")
    _panel(ax, "d")
    ax = fig.add_subplot(sub[0, 1])
    share = mc["share_ll_gain_on_unchanged_pairs"]
    ax.bar([0], [100 * share], color=OI["blue"], width=0.9)
    ax.bar([0], [100 * (1 - share)], bottom=[100 * share], color=OI["sky"], width=0.9)
    ax.text(0, 100 * share / 2, f"{100 * share:.1f}%" + "\nfrom\nun-\nchanged", ha="center", va="center",
            fontsize=7, color="white")
    ax.text(0, 100 * share + 100 * (1 - share) / 2, "re-\nordered", ha="center", va="center", fontsize=7)
    ax.set_xticks([])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of log-loss gain")
    _save(fig, out, "fig2_individuality")


def fig3(V, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.18})
    ax = axs[0]
    rows = [
        ("E20 temporal EEG microstates\nT3 − T2 · within-video concordance", "e20_t3_minus_t2", OI["verm"], "mounted"),
        ("E22 static physiology\nT1C − T0C · within-video concordance", "e22_T1C_minus_T0C", OI["verm"], "mounted"),
        ("E23C physiology on DD\nT1DC − T0DC · DD concordance", "e23cM_T1DC_minus_T0DC", OI["verm"], "mounted"),
        ("E24C static physiology beyond T\nPH1 − T · pairwise accuracy", "e24cM_PH1_vs_T:acc", OI["verm"], "mounted, scored"),
        ("E24C physiology, no history\nPH0 − REF · pairwise accuracy", "e24cM_PH0_vs_REF:acc", OI["verm"], "mounted"),
        ("reference: personal history\nT − REF · pairwise accuracy", "e24cM_T_vs_REF:acc", OI["blue"], "mounted, scored"),
    ]
    e27 = V["e27c"]["value"]
    if e27 and isinstance(e27.get("contrasts"), dict):
        for k, v in e27["contrasts"].items():
            if k.endswith(":acc") and isinstance(v, dict) and v.get("mean") is not None:
                V[f"e27c_{k}"] = {"value": ci(v), "source": f"{OPTIONAL['e27c']}:contrasts.{k}"}
                lab27 = k[:-4].replace('_vs_', ' − ').replace('u|', '(u) ')
                rows.append((f"E27C {lab27} · pairwise accuracy", f"e27c_{k}", OI["orange"], "E27C"))
    n = len(rows)
    if n > 6:
        fig.set_size_inches(7.0, 2.95 + 0.42 * (n - 6))
    for i, (lab, k, c, tag) in enumerate(rows):
        y = n - 1 - i
        val = V[k]["value"]
        if val is None:
            continue
        m, lo, hi = val
        ax.errorbar(100 * m, y, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", color=c, ms=4.5, lw=1.2, capsize=0)
    if not (e27 and isinstance(e27.get("contrasts"), dict)):
        y = -1
        state = "frozen" if V["e27c_freeze"]["value"]["present"] else "in design"
        ax.text(0, y, f"E27C same-horizon successor: {state}, not yet executed",
                ha="center", va="center", fontsize=7.5, color=OI["grey"], style="italic",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OI["light"]))
        ylo = -1.7
    else:
        ylo = -0.7
    ax.axvspan(-100 * MARGIN, 100 * MARGIN, color=OI["light"], alpha=0.55, lw=0)
    ax.axvline(0, color=OI["grey"], lw=0.7)
    ax.set_yticks([n - 1 - i for i in range(n)], [r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(ylo, n - 0.4)
    ax.set_xlim(-3.6, 3.6)
    ax.set_xlabel("contrast (percentage points), 95% crossed bootstrap CI\ngrey band = ±1 pt practical margin")
    ax.set_title("Physiology beyond history: no detectable increment", loc="left")
    _panel(ax, "a")
    # (b) E26C duration feasibility (top) and cardiac support per bin (bottom)
    sub = axs[1].get_subplotspec().subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.95)
    axs[1].remove()
    ax = fig.add_subplot(sub[0, 0])
    C = V["dur_C_physical_annotation_s"]["value"]
    ax.plot([C["min"], C["max"]], [0, 0], color=OI["blue"], lw=1)
    ax.plot([C["p05"], C["p95"]], [0, 0], color=OI["blue"], lw=5, solid_capstyle="butt")
    ax.plot([C["median"]], [0], "o", color="white", mec=OI["blue"], ms=5, mew=1.2)
    ax.axvline(10.0, color=OI["grey"], ls=":", lw=1)
    ax.text(9.9, 0.55, "declared 10 s", ha="right", va="center", fontsize=7.5, color=OI["grey"])
    ax.axvline(12.0, color=OI["verm"], ls="--", lw=1.1)
    elig = V["dur_e26c_eligible"]["value"]
    nal = V["dur_aligned_trials"]["value"]
    ax.text(12.1, 0.0, f"E26C needs ≥12 s:\n{elig:,} of {nal:,} trials", ha="left", va="center", fontsize=7.5,
            color=OI["verm"])
    ax.set_xlim(6.5, 15.5)
    ax.set_ylim(-0.6, 0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("physical clip length, s (min · p5–p95 · median · max)", fontsize=7.5)
    ax.set_title("E26C was infeasible (outcome-blind)", loc="left")
    _panel(ax, "b")
    ax = fig.add_subplot(sub[1, 0])
    sh = V["dur_share_valid_ECG_with_ge2_beats_every_bin"]["value"]
    ks = [2, 3, 5, 6]
    vals = [100 * sh[f"bins_{k}"] for k in ks]
    ax.barh(range(len(ks))[::-1], vals, color=[OI["green"] if v > 90 else OI["orange"] for v in vals], height=0.62)
    for yy, v in zip(range(len(ks))[::-1], vals):
        ax.text(v + 2, yy, f"{v:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(range(len(ks))[::-1], [f"{k} bins" for k in ks], fontsize=7.5)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("% valid ECG windows with ≥2 beats in every bin", fontsize=7.5)
    _panel(ax, "c")
    _save(fig, out, "fig3_incremental_value")


def fig4(V, out):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1, 1.15, 1.1], "wspace": 0.62})
    # (a) E19 stage C exploratory acquisition
    ax = axs[0]
    a, f10 = V["e19_stage_c_adaptive_usable_support"]["value"], V["e19_stage_c_fixed_k10_usable_support"]["value"]
    ia, i5 = V["e19_stage_c_adaptive_late_isc"]["value"], V["e19_stage_c_fixed_k5_late_isc"]["value"]
    ax.bar([0, 1], [f10, a], color=[OI["grey"], OI["green"]], width=0.6)
    ax.set_xticks([0, 1], ["fixed\nK = 10", "adaptive\nstop"])
    ax.set_ylabel("mean usable calibration slots")
    for xx, v in ((0, f10), (1, a)):
        ax.text(xx, v + 0.15, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_ylim(0, 11.5)
    ax.set_title("Adaptive stopping (E19)", loc="left")
    ax.text(1, a + 1.3, f"−{100 * V['e19_slot_reduction']['value']:.1f}%", ha="center", fontsize=7.5, color=OI["green"],
            fontweight="bold")
    _ = (ia, i5)  # reported in the caption (exploratory; no CI in the ledger)
    _panel(ax, "a")
    # (b) illustrative decision risk r(p) = min(p, 1-p, c)
    ax = axs[1]
    p = np.linspace(0, 1, 401)
    c = 0.35
    r = np.minimum(np.minimum(p, 1 - p), c)
    ax.plot(p, np.minimum(p, 1 - p), color=OI["grey"], lw=0.8, ls=":", label="no abstention")
    ax.plot(p, r, color=OI["blue"], lw=1.6, label=f"r(p), c = {c}")
    ax.axvspan(c, 1 - c, color=OI["sky"], alpha=0.2, lw=0)
    ax.text(0.5, 0.04, "abstain", ha="center", fontsize=7.5)
    ax.set_xlabel("P(clip a rated above clip b | X)")
    ax.set_ylabel("Bayes decision risk")
    ax.set_ylim(0, 0.55)
    ax.set_title("Decision risk (illustrative)", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.2, borderpad=0.1)
    _panel(ax, "b")
    # (c) measured decision loss vs coverage (E25C)
    ax = axs[2]
    dl = V["math_dl"]["value"]
    for k, c_, mk in (("R0", OI["grey"], "o"), ("RC", OI["purple"], "s"), ("RT", OI["blue"], "D")):
        ax.plot(dl[k]["decision_coverage"], dl[k]["decision_loss"], mk, color=c_, ms=5)
        ax.annotate(k, (dl[k]["decision_coverage"], dl[k]["decision_loss"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5)
    m, lo, hi = V["e25c_RT_vs_RC:decision_loss_reduction"]["value"]
    ax.set_xlabel("share of pairs decided")
    ax.set_ylabel("decision loss (c = 0.35)")
    ax.set_title("Decision loss (E25C)", loc="left")
    ax.text(0.03, 0.04, f"RT − RC loss reduction\n{m:.4f} [{lo:.4f}, {hi:.4f}]", transform=ax.transAxes, fontsize=7)
    ax.margins(x=0.35, y=0.35)
    _panel(ax, "c")
    _save(fig, out, "fig4_evidence_sufficiency")


def fig5(V, out):
    """Robustness trade-off from the E30C receipt aggregates (descriptive; hypothetical prevalence)."""
    if "regret_max_POP" not in V:
        return
    arms = ["POP", "PERSONAL", "FIXED_SHRINK", "TRIM1", "GATE_TRIM"]
    col = {"POP": OI["grey"], "PERSONAL": OI["blue"], "FIXED_SHRINK": OI["green"], "TRIM1": OI["orange"],
           "GATE_TRIM": OI["verm"]}
    lab = {"POP": "POP (prior only)", "PERSONAL": "PERSONAL (M18)", "FIXED_SHRINK": "fixed ½ shrink",
           "TRIM1": "always trim 1", "GATE_TRIM": "stability gate"}
    m = lambda x, e: V[f"regret_mae_{x}_{e}"]["value"]  # noqa: E731
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.5})
    p = np.linspace(0, 1, 201)
    for ax, e, title in ((axs[0], "SHIFT", "coherent shift ±1"), (axs[1], "SPIKE", "one value per coordinate ±4")):
        for x in arms:
            ax.plot(p, (1 - p) * m(x, "CLEAN") + p * m(x, e), color=col[x], lw=1.4, label=lab[x])
        ax.set_xlabel(f"hypothetical share of {e}")
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 1 if e == "SPIKE" else 0.3)
        ax.set_ylim(0.97, 1.03 if e == "SPIKE" else 1.06)
    axs[0].set_ylabel("mixture MAE (lower is better)")
    _panel(axs[0], "a")
    _panel(axs[1], "b")
    ax = axs[2]
    allarms = ["POP", "PERSONAL", "FIXED_SHRINK", "MEDIAN", "TRIM1", "GATE_TRIM", "GATE_SHRINK"]
    for x in allarms:
        ax.scatter(V[f"regret_worst_mae_{x}"]["value"], V[f"regret_max_{x}"]["value"], s=18,
                   color=col.get(x, OI["purple"]), zorder=3)
        off = {"PERSONAL": (-34, -9), "TRIM1": (-30, 3), "GATE_TRIM": (4, 4), "MEDIAN": (-26, -10)}.get(x, (4, 2))
        ax.annotate(x.replace("_", " ").lower(), (V[f"regret_worst_mae_{x}"]["value"], V[f"regret_max_{x}"]["value"]),
                    fontsize=6, xytext=off, textcoords="offset points")
    ax.set_xlabel("worst-condition MAE")
    ax.set_ylabel("worst-condition regret")
    ax.set_title("two objectives", loc="left")
    _panel(ax, "c")
    axs[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.text(0.0, -0.08, "E30C receipt aggregates, 109 held sessions (exposed). Prevalence is hypothetical; descriptive, "
             "selects no method.", fontsize=6.5)
    _save(fig, out, "fig5_robustness_tradeoff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fam = _fonts()
    D, meta = load()
    V = collect(D)
    fig1(V, out)
    fig2(V, out)
    fig3(V, out)
    fig4(V, out)
    fig5(V, out)
    (out / "FIGURE_VALUES.json").write_text(json.dumps(V, indent=1, default=float), encoding="utf-8")
    (out / "SOURCES.json").write_text(json.dumps({"font": fam, "matplotlib": matplotlib.__version__,
                                                  "numpy": np.__version__, "inputs": meta}, indent=1), encoding="utf-8")
    print("figures written to", out)


if __name__ == "__main__":
    main()
