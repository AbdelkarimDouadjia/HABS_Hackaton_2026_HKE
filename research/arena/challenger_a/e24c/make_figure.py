"""E24C figure from E24C_PART_L_RESULTS.json (aggregates only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
d = json.loads((H / "E24C_PART_L_RESULTS.json").read_text(encoding="utf-8"))
sc, c = d["e23c_scale_challenge"]["contrasts"], d["analysis"]["contrasts"]
left = [("Rating taste (E23C TASTE)", sc["TASTE_vs_T0"]), ("Personal slope, rolling (incl. slope drift)", sc["SCALE_ROLL_vs_T0"]),
        ("Pure personal slope, support only", sc["SCALE_SUP_vs_T0"]), ("Taste beyond rolling slope", sc["TASTE_vs_SCALE_ROLL"])]
right = [("Personal slope (B2 vs B1; ~0 by construction)", c["B2_vs_B1:acc"]), ("Theme history (T vs REF)", c["T_vs_REF:acc"]),
         ("Theme history vs time-matched (T vs LAG)", c["T_vs_LAG:acc"])]
ctrl = d["analysis"]["donor_control"]
fig, ax = plt.subplots(2, 1, figsize=(9, 7.2), gridspec_kw={"hspace": 0.55})
for a, rows, col, title, xl in (
        (ax[0], left, "#8c510a", "Magnitude estimand (E23C double difference)", "DD concordance gain over context"),
        (ax[1], right, "#01665e", "Scale-invariant estimand (E24C ordering)", "Ordering accuracy gain")):
    for k, (lab, v) in enumerate(rows):
        y = len(rows) - k
        a.plot(v["ci95"], [y, y], color=col, lw=3)
        a.plot(v["mean"], y, "o", color=col, ms=8)
        a.annotate(f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", xy=(1.02, y),
                   xycoords=("axes fraction", "data"), va="center", fontsize=8, color="#333")
    a.set_yticks(range(len(rows), 0, -1), [r[0] for r in rows], fontsize=9)
    a.axvline(0, color="#555", lw=1)
    if a is ax[1]:
        a.axvline(0.01, color="#555", lw=1, ls=":")
    a.set_title(title, fontsize=10, loc="left")
    a.set_xlabel(xl + " (95% crossed participant x video CI)", fontsize=8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
y0 = 0
ax[1].plot([ctrl["q025"], ctrl["q975"]], [y0 + 0.2, y0 + 0.2], color="#999", lw=3)
ax[1].plot(ctrl["mean_acc_minus_REF"], y0 + 0.2, "o", color="#999", ms=7)
ax[1].annotate(f"{ctrl['mean_acc_minus_REF']:+.3f} [{ctrl['q025']:+.3f}, {ctrl['q975']:+.3f}]", xy=(1.02, y0 + 0.2),
               xycoords=("axes fraction", "data"), va="center", fontsize=8, color="#666")
ax[1].set_yticks([3, 2, 1, 0.2], [r[0] for r in right] + ["Wrong-person donor history (control)"], fontsize=9)
ax[1].set_xlim(-0.006, 0.014)
ax[1].set_ylim(-0.3, len(right) + 0.7)
fig.text(0.01, -0.08, "E24C Part L, labels (211 IDs, 252 videos); exposed population, explanatory. Dotted line (lower panel): "
         "0.01 practical margin. Personal-slope predictors without stimulus-specific personal information reach 45-61% of "
         "E23C's taste DD gain (point ratios, no CI). On the scale-invariant ordering target, theme history adds +0.007 "
         "(frozen label: inconclusive; point estimate below the margin, CI crosses it). "
         "Control interval = 2.5-97.5% range of 100 donor draws, not a CI.",
         fontsize=7.5, color="#444", wrap=True)
fig.savefig(H / "E24C_figure.png", dpi=150, bbox_inches="tight")
print("ok")
