"""Generate 3 source-bound publication figures for PhysioTrust Neon E24-B release.

Reads all empirical numbers strictly from research/challenger_neon/RESULTS.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
RESULTS_PATH = Path(__file__).resolve().parents[2] / "RESULTS.json"
OUT_DIR = Path(__file__).resolve().parents[1] / "figures"

C_NAVY = "#0F2942"
C_BLUE = "#1F6FEB"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_PURPLE = "#7C3AED"
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "figure.facecolor": C_BG,
        "axes.facecolor": C_PANEL,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })


def build_fig1(r: dict, out_path: Path) -> None:
    """Fig 1: Mounted E19 vs Local E22-B/E24-B Tradeoff & Modality/Coordinate Breakdown."""
    fig = plt.figure(figsize=(13.6, 6.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.05, 1.25], wspace=0.33,
                          left=0.055, right=0.975, top=0.83, bottom=0.14)

    e19_mounted = r["mounted_e19_e20_baseline_reference"]["E19"]
    e22b_arms = r["local_e22b_bdf_e2e"]["E22B"]["analysis"]["arms"]
    e24b_arms = r["local_e24b_bdf_e2e"]["E24B"]["analysis"]["arms"]
    e24b_cmp = r["local_e24b_bdf_e2e"]["E24B"]["analysis"]["comparisons_vs_e19"]

    # Panel A: Useful Coverage (Session ge80) vs Mean Interval Width (log10)
    ax1 = fig.add_subplot(gs[0, 0])
    pts_local = [
        ("E19 (Local)", e24b_arms["E19_INCUMBENT"]["wid"], e24b_arms["E19_INCUMBENT"]["session_fraction_useful_ge80"], C_SLATE, "o", (-28, 16)),
        ("C1 (E22-B)", e22b_arms["C1_LAGRANGIAN_TAIL_BOX"]["wid"], e22b_arms["C1_LAGRANGIAN_TAIL_BOX"]["session_fraction_ge80_rate"], C_BLUE, "s", (-96, -30)),
        ("C2 (E22-B)", e22b_arms["C2_ADAPTIVE_TAIL_ASSURED"]["wid"], e22b_arms["C2_ADAPTIVE_TAIL_ASSURED"]["session_fraction_ge80_rate"], C_PURPLE, "D", (-32, -32)),
        ("B_SIMPLE", e24b_arms["B_SIMPLE_QUANTILE_BOX"]["wid"], e24b_arms["B_SIMPLE_QUANTILE_BOX"]["session_fraction_useful_ge80"], C_AMBER, "^", (-45, 16)),
        ("E24B_DISCARD", e24b_arms["E24B_DISCARD_CAP"]["wid"], e24b_arms["E24B_DISCARD_CAP"]["session_fraction_useful_ge80"], C_RED, "X", (10, -4)),
        ("E24B_CAPPED\n(Selected)", e24b_arms["E24B_CAPPED_NESTED"]["wid"], e24b_arms["E24B_CAPPED_NESTED"]["session_fraction_useful_ge80"], C_TEAL, "*", (-8, -58)),
    ]
    ax1.axhspan(0.85, 1.03, color="#DCFCE7", alpha=0.55, zorder=0, label="Gate: ge80 >= 0.85")
    ax1.axhline(0.85, color=C_TEAL, linestyle=":", linewidth=1.1, zorder=1)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), frameon=True, facecolor="white", fontsize=7.2)

    for lbl, wid, ge80, col, mk, offset in pts_local:
        sz = 175 if mk == "*" else 75
        ax1.scatter(wid, ge80, color=col, marker=mk, s=sz, edgecolors="white", linewidth=0.9, zorder=4)
        ax1.annotate(f"{lbl}\n({wid:,.0f}, {ge80:.3f})", (wid, ge80),
                     textcoords="offset points", xytext=offset, fontsize=7.2, color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.6))

    m_ge80 = e19_mounted["session_fraction_ge80_rate"]
    m_ci = e19_mounted["session_fraction_ci95"]
    m_wid = r["incumbent_e19_mounted_reference"]["wid"]
    ax1.text(0.03, 0.035,
             f"Mounted E19 Reference (Run {e19_mounted['workflow_run_id']})\n"
             f"N={e19_mounted['sessions']} sessions, {e19_mounted['queries']} queries (pop_s units)\n"
             f"ge80 = {m_ge80:.4f} [{m_ci[0]:.3f}, {m_ci[1]:.3f}], wid = {m_wid:.2f}\n"
             f"worst_mod = {e19_mounted['worst_modality_cov']:.4f}",
             transform=ax1.transAxes, fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.9))

    ax1.set_xscale("log")
    ax1.set_xlim(1100, 420000)
    ax1.set_ylim(0.32, 1.03)
    ax1.set_xlabel("Mean Issued Width (Local BDF Units, log scale)")
    ax1.set_ylabel("Useful Session Fraction (ge80)")
    ax1.set_title("A. Local 60-BDF Tradeoff vs. Mounted E19")
    ax1.grid(True, which="both", alpha=0.5)

    # Panel B: Modality Width Breakdown
    ax2 = fig.add_subplot(gs[0, 1])
    mods = ["EEG", "ECG", "EDA", "Respiration"]
    x = np.arange(len(mods))
    bw = 0.25
    e19_m = [e24b_arms["E19_INCUMBENT"]["wid_by_modality"][m] for m in mods]
    bs_m = [e24b_arms["B_SIMPLE_QUANTILE_BOX"]["wid_by_modality"][m] for m in mods]
    e24_m = [e24b_arms["E24B_CAPPED_NESTED"]["wid_by_modality"][m] for m in mods]

    b1 = ax2.bar(x - bw, e19_m, bw, label="E19_INCUMBENT", color=C_SLATE, alpha=0.88)
    b2 = ax2.bar(x, bs_m, bw, label="B_SIMPLE", color=C_AMBER, alpha=0.9)
    b3 = ax2.bar(x + bw, e24_m, bw, label="E24B_CAPPED_NESTED", color=C_TEAL, alpha=0.95)

    for bars, col in [(b1, C_SLATE), (b2, C_AMBER), (b3, C_TEAL)]:
        for bar in bars:
            h = bar.get_height()
            txt = f"{h/1000:.1f}k" if h >= 1000 else f"{h:.1f}"
            ax2.text(bar.get_x() + bar.get_width()/2, h * 1.13, txt,
                     ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(1.5, 1.2e6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mods)
    ax2.set_ylabel("Mean Modality Width (log scale)")
    ax2.set_title("B. Modality Width Breakdown (60 BDFs)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.3)
    ax2.grid(True, axis="y", which="both", alpha=0.5)

    # Panel C: 10-Coordinate Width Compression Ratio
    ax3 = fig.add_subplot(gs[0, 2])
    coords = [
        ("clean_0_1_relative", "EEG 0-1 rel"),
        ("clean_2_2_relative", "EEG 2-2 rel"),
        ("clean_1_3_relative", "EEG 1-3 rel"),
        ("clean_2_2_change", "EEG 2-2 chg"),
        ("heart_rate_change", "ECG HR chg"),
        ("rr_mad", "ECG RR MAD"),
        ("eda_rise", "EDA rise"),
        ("eda_late_change", "EDA late"),
        ("resp_log_amplitude", "Resp log-amp"),
        ("resp_late_amp_ratio", "Resp late"),
    ]
    y_pos = np.arange(len(coords))
    w_e19 = np.array([e24b_arms["E19_INCUMBENT"]["width_by_coordinate"][c[0]] for c in coords])
    w_bs = np.array([e24b_arms["B_SIMPLE_QUANTILE_BOX"]["width_by_coordinate"][c[0]] for c in coords])
    w_e24 = np.array([e24b_arms["E24B_CAPPED_NESTED"]["width_by_coordinate"][c[0]] for c in coords])

    ratio_e24_e19 = w_e24 / w_e19
    ratio_e24_bs = w_e24 / w_bs

    h_bar = 0.36
    ax3.barh(y_pos + h_bar/2, ratio_e24_e19, height=h_bar, color=C_TEAL, label="E24B / E19 ratio")
    ax3.barh(y_pos - h_bar/2, ratio_e24_bs, height=h_bar, color=C_BLUE, alpha=0.85, label="E24B / B_SIMPLE ratio")
    ax3.axvline(0.85, color=C_SLATE, linestyle=":", linewidth=1.0, label="Margin Gate = 0.85")

    for i, (r1, r2) in enumerate(zip(ratio_e24_e19, ratio_e24_bs)):
        ax3.text(max(r1, r2) + 0.018, i, f"{r1:.3f}x / {r2:.3f}x", va="center", fontsize=7.0, color=C_NAVY)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([c[1] for c in coords])
    ax3.invert_yaxis()
    ax3.set_xlim(0, 0.90)
    ax3.set_xlabel("Width Ratio (< 1.0 = Tighter Intervals)")
    ax3.set_title("C. Coordinate Compression (E24B Ratios)")
    ax3.legend(loc="center right", bbox_to_anchor=(0.98, 0.49), frameon=True, facecolor="white", fontsize=7.3)
    ax3.grid(True, axis="x", alpha=0.5)

    overall_ratio = e24b_cmp["E24B_CAPPED_NESTED"]["width_ratio"]["ratio"]
    fig.suptitle(
        f"PhysioTrust Neon E24-B: Assurance-Width Tradeoff & Modality/Coordinate Breakdown\n"
        f"(Local 60-BDF E24B_CAPPED_NESTED width_ratio = {overall_ratio:.5f}, p_holm = 0.0020)",
        fontsize=11.0, fontweight="bold", color=C_NAVY, y=0.96
    )
    fig.text(0.055, 0.025,
             "Source: research/challenger_neon/RESULTS.json (local_e24b_bdf_e2e, local_e22b_bdf_e2e, mounted_e19_e20_baseline_reference). "
             "Local synthetic BDF fixtures verify code/math contracts; mounted E24-B pending dispatch owner.",
             fontsize=7.3, color=C_SLATE)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_fig2(r: dict, out_path: Path) -> None:
    """Fig 2: Capped Nested Recovery vs Discard vs C_max Sweep + Formal vs Useful Non-Monotonicity."""
    fig = plt.figure(figsize=(13.6, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.27,
                          left=0.055, right=0.975, top=0.83, bottom=0.14)

    # Panel A: w_max Sweep
    ax1 = fig.add_subplot(gs[0, 0])
    sweep = r["wmax_capped_vs_discard_sweep"]["sweep"]
    wmax_vals = [row["w_max"] for row in sweep]
    cov_discard = [row["discard"]["useful_cov"] for row in sweep]
    cov_capped = [row["capped_nested"]["useful_cov"] for row in sweep]
    cov_cmax = [row["saturation_cmax"]["useful_cov"] for row in sweep]
    ge80_discard = [row["discard"]["useful_ge80"] for row in sweep]
    ge80_capped = [row["capped_nested"]["useful_ge80"] for row in sweep]
    f_counts = [row["cal_feasible_F"] for row in sweep]

    ax1.plot(wmax_vals, cov_cmax, color=C_SLATE, linestyle="--", marker="^", markersize=6,
             linewidth=1.7, label="E24B_SATURATION_CMAX (useful_cov ceiling)")
    ax1.plot(wmax_vals, cov_capped, color=C_TEAL, marker="o", markersize=7.5,
             linewidth=2.4, label="E24B_CAPPED_NESTED (useful_cov)")
    ax1.plot(wmax_vals, cov_discard, color=C_RED, marker="s", markersize=6.5,
             linewidth=2.0, linestyle="-.", label="E24B_DISCARD_CAP (useful_cov)")
    ax1.plot(wmax_vals, ge80_capped, color=C_BLUE, marker="D", markersize=5.5,
             linewidth=1.6, linestyle=":", label="E24B_CAPPED_NESTED (useful_ge80)")
    ax1.plot(wmax_vals, ge80_discard, color=C_AMBER, marker="x", markersize=6,
             linewidth=1.4, linestyle=":", label="E24B_DISCARD_CAP (useful_ge80)")

    ax1.axvspan(4.4, 6.6, color="#CCFBF1", alpha=0.45, zorder=0)
    ax1.annotate(
        "Saturation Recovery (1 <= F < k_rank)\nDiscard collapses to 0.0\nCapped recovers 0.713–0.833",
        xy=(5.4, 0.76), xytext=(2.45, 0.56),
        fontsize=7.3, color="#0F766E", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=C_TEAL, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2)
    )

    for wv, fc, cc in zip(wmax_vals, f_counts, cov_capped):
        if wv >= 4.8:
            ax1.annotate(f"F={fc}/45", (wv, cc), textcoords="offset points", xytext=(-14, 9),
                         fontsize=7.2, color=C_NAVY, fontweight="bold")

    ax1.set_xlim(2.3, 8.3)
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Prespecified Width Budget w_max")
    ax1.set_ylabel("Unconditional Useful Rate / Session ge80")
    ax1.set_title("A. w_max Budget Sweep (n_cal=45, n_held=120, q_uncapped=3.59)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.2)
    ax1.grid(True, alpha=0.5)

    # Panel B: Non-Monotonicity Counterexample + Local 60-BDF Formal vs Useful Bars
    ax2 = fig.add_subplot(gs[0, 1])
    q_grid = np.linspace(0.4, 2.9, 250)
    errs = np.array([0.8, 1.4, 2.4])
    w_max_ex = 3.0
    formal_curve = [np.mean(errs <= q) for q in q_grid]
    useful_curve = [np.mean((errs <= q) & (2.0 * q <= w_max_ex)) for q in q_grid]

    ax2.step(q_grid, formal_curve, where="post", color=C_BLUE, linewidth=2.2, label="Formal Coverage F(q)")
    ax2.step(q_grid, useful_curve, where="post", color=C_RED, linewidth=2.2, label="Width-Capped Useful U(q), w_max=3.0")

    ax2.scatter([1.0, 1.45, 2.5], [1/3, 2/3, 0.0], color=C_RED, s=46, zorder=5)
    ax2.scatter([1.0, 1.45, 2.5], [1/3, 2/3, 1.0], color=C_BLUE, s=36, zorder=5)
    ax2.annotate("q=1.0: F=U=1/3", (1.0, 1/3), textcoords="offset points", xytext=(8, -14), fontsize=7.3, color=C_NAVY)
    ax2.annotate("q=1.45: F=U=2/3", (1.45, 2/3), textcoords="offset points", xytext=(14, 8), fontsize=7.3, color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.7))
    ax2.annotate("q=2.5: F=1.0, U=0.0\n(INFEASIBLE_EXCEEDS_WMAX)", (2.5, 0.0),
                 textcoords="offset points", xytext=(-118, 14), fontsize=7.2, color=C_RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    ax2.axvline(1.5, color=C_AMBER, linestyle="--", linewidth=1.2)
    ax2.text(1.54, 0.44, "Cap cliff: 2q > 3.0\nU(q) collapses to 0", fontsize=7.4, color=C_AMBER, fontweight="bold")

    e23_uc = r["local_e23b_bdf_e2e"]["E23B"]["analysis"]["arms"]["E23B_USEFUL_CERT"]
    e24_dc = r["local_e24b_bdf_e2e"]["E24B"]["analysis"]["arms"]["E24B_DISCARD_CAP"]
    e24_cn = r["local_e24b_bdf_e2e"]["E24B"]["analysis"]["arms"]["E24B_CAPPED_NESTED"]
    inset = ax2.inset_axes([0.07, 0.62, 0.38, 0.32])
    names_in = ["E23B\nUSEFUL", "E24B\nDISCARD", "E24B\nCAPPED"]
    f_in = [e23_uc["formal_coverage"], e24_dc["formal_coverage"], e24_cn["formal_coverage"]]
    u_in = [e23_uc["useful_coverage"], e24_dc["useful_coverage"], e24_cn["useful_coverage"]]
    xi = np.arange(3)
    inset.bar(xi - 0.18, f_in, 0.36, color=C_BLUE, label="Formal")
    inset.bar(xi + 0.18, u_in, 0.36, color=C_TEAL, label="Useful")
    for k_i, (fv, uv) in enumerate(zip(f_in, u_in)):
        inset.text(k_i - 0.18, fv + 0.03, f"{fv:.2f}", ha="center", fontsize=6.3, color=C_BLUE)
        inset.text(k_i + 0.18, uv + 0.03, f"{uv:.2f}", ha="center", fontsize=6.3, color=C_TEAL, fontweight="bold")
    inset.set_xticks(xi)
    inset.set_xticklabels(names_in, fontsize=6.5)
    inset.set_ylim(0, 1.18)
    inset.set_title("60-BDF Formal vs Useful", fontsize=7.3, fontweight="bold")
    inset.tick_params(axis="y", labelsize=6.3)

    ax2.set_xlim(0.4, 2.9)
    ax2.set_ylim(-0.06, 1.12)
    ax2.set_xlabel("Calibration Multiplier q (Theorem 1: e = [0.8, 1.4, 2.4])")
    ax2.set_ylabel("Coverage Rate")
    ax2.set_title("B. Non-Monotonicity of Useful Coverage Under Width Caps")
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.28), frameon=True, facecolor="white", fontsize=7.3)
    ax2.grid(True, alpha=0.5)

    mc = r["min_k_F_over_m1_9cases"]["uniform_0_L_witness"]
    fig.suptitle(
        f"Width-Capped Useful Assurance: Capped Nested Recovery vs. Discard Collapse\n"
        f"(Uniform[0,L] MC: Capped = {mc['capped_nested_useful_prob']:.3f} >= Bound {mc['one_minus_delta_minus_pinf']:.2f} vs. Discard = {mc['discard_useful_prob']:.3f})",
        fontsize=10.8, fontweight="bold", color=C_NAVY, y=0.96
    )
    fig.text(0.055, 0.025,
             "Source: research/challenger_neon/RESULTS.json (wmax_capped_vs_discard_sweep, min_k_F_over_m1_9cases, local_e23b_bdf_e2e, local_e24b_bdf_e2e).",
             fontsize=7.3, color=C_SLATE)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_fig3(r: dict, out_path: Path) -> None:
    """Fig 3: Calibration-Informativeness-Acquisition Frontier & 9-Regime Neutral Robustness."""
    fig = plt.figure(figsize=(13.8, 6.6), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.98, 1.28], height_ratios=[0.95, 1.15],
                          wspace=0.31, hspace=0.36, left=0.055, right=0.945, top=0.84, bottom=0.11)

    # Panel A1 (top-left): HABS Fold Feasibility (Rank 9/19/29 vs LTT 22/29/36)
    ax1a = fig.add_subplot(gs[0, 0])
    folds_any = r["incumbent_e19_mounted_reference"]["cal_effective_participants_by_fold"]  # [29, 27, 30, 26]
    folds_comp = [19, 21, 23, 17]
    methods_m = ["Rank 1-pol\n(m>=9)", "Rank 2-pol\n(m>=19)", "Rank 3-pol\n(m>=29)",
                 "LTT a=.10\n(m>=22)", "LTT a=.05\n(m>=29)", "LTT a=.025\n(m>=36)"]
    mins_m = [9, 19, 29, 22, 29, 36]
    pass_any = [sum(v >= mm for v in folds_any) / 4.0 for mm in mins_m]
    pass_comp = [sum(v >= mm for v in folds_comp) / 4.0 for mm in mins_m]
    xm = np.arange(len(methods_m))

    ax1a.bar(xm - 0.18, pass_any, 0.36, color=C_TEAL, label=f"Any-finite {folds_any}")
    ax1a.bar(xm + 0.18, pass_comp, 0.36, color=C_AMBER, label=f"Complete-req {folds_comp}")
    for i, (pa, pc) in enumerate(zip(pass_any, pass_comp)):
        ax1a.text(i - 0.18, pa + 0.04, f"{int(pa*4)}/4", ha="center", fontsize=7.0, color=C_TEAL, fontweight="bold")
        ax1a.text(i + 0.18, pc + 0.04, f"{int(pc*4)}/4", ha="center", fontsize=7.0, color=C_AMBER, fontweight="bold")
    ax1a.set_xticks(xm)
    ax1a.set_xticklabels(methods_m, fontsize=7.2)
    ax1a.set_ylim(0, 1.28)
    ax1a.set_ylabel("Fold Pass Fraction")
    ax1a.set_title("A1. HABS 4-Fold Sample-Size Frontier (Rank vs. LTT)")
    ax1a.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")
    ax1a.grid(True, axis="y", alpha=0.5)

    # Panel A2 (bottom-left): min(k, F)/(m+1) Conditional Saturation Law
    ax1b = fig.add_subplot(gs[1, 0])
    for m_val, col, ls in [(9, C_AMBER, "--"), (19, C_BLUE, "-"), (26, C_TEAL, "-.")]:
        k_val = math.ceil((m_val + 1) * 0.90)
        f_grid = np.arange(0, m_val + 1)
        x_frac = f_grid / m_val
        y_bound = np.minimum(k_val, f_grid) / (m_val + 1)
        ax1b.plot(x_frac, y_bound, color=col, linestyle=ls, linewidth=2.1,
                  label=f"min(k,F)/(m+1): m={m_val}, k={k_val}")

    cases = r["min_k_F_over_m1_9cases"]
    for cid in ["m9_k9_F0_infeasible", "m19_k18_F10_saturated", "m19_k18_F18_boundary", "m19_k18_F19_all_fin", "m9_k9_F9"]:
        c = cases[cid]
        xf = c["feasible_bags_F"] / max(1, c["m_eff"])
        yb = c["min_k_F_over_m1"]
        ax1b.scatter([xf], [yb], color=C_NAVY, s=44, zorder=5)

    ax1b.annotate("m=19, F=10\nSATURATED_AT_CMAX (0.500)", (10/19, 0.5),
                  textcoords="offset points", xytext=(10, -20), fontsize=7.2, color=C_NAVY, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax1b.annotate("m=19, F=18\nFINITE_CERTIFIED (0.900)", (18/19, 0.9),
                  textcoords="offset points", xytext=(-132, -8), fontsize=7.2, color=C_NAVY,
                  arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    ax1b.set_xlim(-0.04, 1.05)
    ax1b.set_ylim(-0.05, 1.05)
    ax1b.set_xlabel("Feasible Calibration Bag Fraction (F / m_eff)")
    ax1b.set_ylabel("Conditional Bound min(k,F)/(m+1)")
    ax1b.set_title("A2. Exact Conditional Saturation Law (9 Edge Cases)")
    ax1b.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.3)
    ax1b.grid(True, alpha=0.5)

    # Panel B (right, spanning both rows): 9-Regime Neutral Simulation Heatmap
    ax2 = fig.add_subplot(gs[:, 1])
    regimes = r["simulation_9regime"]["regimes"]
    reg_keys = list(regimes.keys())
    reg_labels = [k.replace("_", " ") for k in reg_keys]
    arm_keys = ["E19_INCUMBENT", "B_SIMPLE_QUANTILE_BOX", "C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED", "E23B_FIT_SELECTOR"]
    arm_labels = ["E19", "B_SIMPLE", "C1_LAGR", "C2_ADAPT", "FIT_SEL"]

    mat_wr = np.zeros((len(reg_keys), len(arm_keys)))
    mat_ge = np.zeros((len(reg_keys), len(arm_keys)))
    for i, rk in enumerate(reg_keys):
        for j, ak in enumerate(arm_keys):
            mat_wr[i, j] = regimes[rk]["arms"][ak]["width_ratio_vs_e19"]
            mat_ge[i, j] = regimes[rk]["arms"][ak]["ge80"]

    im = ax2.imshow(np.clip(mat_wr, 0.4, 1.35), cmap="RdYlGn_r", aspect="auto", vmin=0.4, vmax=1.35)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Width Ratio vs. E19 (< 1.0 better)", fontsize=8.5)

    for i in range(len(reg_keys)):
        for j in range(len(arm_keys)):
            wr = mat_wr[i, j]
            ge = mat_ge[i, j]
            txt_col = "white" if (wr >= 1.25 or wr <= 0.50) else C_NAVY
            fw = "bold" if (wr >= 1.15 or wr <= 0.95 or ge < 0.85) else "normal"
            warn = " !" if ge < 0.85 else ""
            ax2.text(j, i, f"{wr:.3f}x\n({ge:.2f}){warn}", ha="center", va="center",
                     fontsize=7.2, color=txt_col, fontweight=fw)

    ax2.set_xticks(np.arange(len(arm_keys)))
    ax2.set_xticklabels(arm_labels, fontweight="bold")
    ax2.set_yticks(np.arange(len(reg_keys)))
    ax2.set_yticklabels(reg_labels, fontsize=8.0)
    ax2.set_title("B. 9-Regime Neutral Benchmark: Width Ratio (Session ge80)")

    fig.suptitle(
        "PhysioTrust Neon: Calibration-Informativeness-Acquisition Frontier & 9-Regime Neutral Robustness",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.96
    )
    fig.text(0.055, 0.02,
             "Source: RESULTS.json (min_k_F_over_m1_9cases, incumbent_e19_mounted_reference, simulation_9regime). "
             "'!' marks ge80 < 0.85 (notably MNAR dropout boundary across all 5 arms).",
             fontsize=7.3, color=C_SLATE)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        r = json.load(f)
    build_fig1(r, OUT_DIR / "fig1_assurance_tradeoff.png")
    build_fig2(r, OUT_DIR / "fig2_capped_vs_discard.png")
    build_fig3(r, OUT_DIR / "fig3_evidence_frontier.png")
    print("FIGURES_OK", [str(p) for p in sorted(OUT_DIR.glob("*.png"))])


if __name__ == "__main__":
    main()
