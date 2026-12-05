"""OMEGA summary figure from committed aggregate results (E25C Part L, E24C Part M mounted).

    python -B research/arena/challenger_a/omega/make_omega_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H = Path(__file__).resolve().parent
A = H.parent
e25 = json.loads((A / "e25c" / "E25C_PART_L_RESULTS.json").read_text(encoding="utf-8"))["analysis"]["contrasts"]
m24 = json.loads((A / "e24c" / "mounted" / "physiotrust_e24c_study.json").read_text(encoding="utf-8"))["E24C"]["analysis"]["contrasts"]

rows = [
    ("Consistency only (RC vs R0)\nKaplan-Damary scale, rank-native", e25["RC_vs_R0:acc"], e25["RC_vs_R0:ll_reduction"], "#4a6fa5"),
    ("Personal ordinal theme history\n(RT vs RC; primary E25C)", e25["RT_vs_RC:acc"], e25["RT_vs_RC:ll_reduction"], "#2f7d4f"),
    ("Rank-native vs numeric personal\n(RT vs E24C T): price of invariance", e25["RT_vs_NT:acc"], e25["RT_vs_NT:ll_reduction"], "#8a6d3b"),
    ("Static clip physiology, mounted\n(E24C PH1 vs T)", m24["PH1_vs_T:acc"], m24["PH1_vs_T:ll_reduction"], "#9b3d3d"),
]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for j, (title, key) in enumerate((("Ordering accuracy gain", 1), ("Log-loss reduction (proper score)", 2))):
    for i, r in enumerate(rows):
        c = r[key]
        y = len(rows) - 1 - i
        ax[j].plot(c["ci95"], [y, y], color=r[3], lw=4, solid_capstyle="butt")
        ax[j].plot([c["mean"]], [y], "o", color=r[3], ms=8)
        ax[j].text(0.0165, y, f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]", va="center", fontsize=8,
                   color="#333")
    ax[j].axvline(0, color="#333", lw=1)
    if key == 1:
        ax[j].axvline(0.01, color="#777", lw=1, ls=":")
    ax[j].set_xlim(-0.016, 0.03)
    ax[j].set_title(title, fontsize=10, loc="left")
    ax[j].spines[["top", "right"]].set_visible(False)
ax[0].set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
fig.text(0.01, -0.06, "E25C Part L: labels, 211 IDs, 382,248 pairs incl. 5,507 ties (ties = 0.5); E24C Part M: organizer-"
         "mounted, 203 IDs, 200,423 untied pairs. 95% crossed participant x video CIs (1,000 draws, conditional on fitted "
         "predictions); participant-equal weights.\nExposed populations (explanatory). Dotted line: 0.01 practical margin. "
         "Frozen labels: E25C inconclusive; E24C Part M physiology_ordering_meaningful_gain_excluded.",
         fontsize=7.5, color="#444")
fig.tight_layout()
fig.savefig(H / "OMEGA_figure.png", dpi=150, bbox_inches="tight")
print("ok")
