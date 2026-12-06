"""LEVIATHAN §30 key figures 2 and 3 (key figure 1, forecasting performance, already exists as the jury figures).

    python -B research/arena/challenger_a/leviathan/figures/make_key_figures.py          # write
    python -B research/arena/challenger_a/leviathan/figures/make_key_figures.py --check  # values only, exit 1 on drift

K2  Calibration robustness across modalities and interventions. MEASURED aggregates of the E30C organiser receipt
    (exposed population; descriptive, post hoc; selects no method).
K3  Bounded personalization versus retained predictive value. Panel a is MATHEMATICAL (LEVIATHAN T2, T5); panel b is
    a SYNTHETIC training set (E32A engine). Neither panel is a measured HABS result, and E32A has not been run.

Evidence classes are encoded three ways: badge text, badge colour and badge border style
(measured = solid, mathematical = dashed, synthetic = dotted).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
LEV = HERE.parent
CA = LEV.parent
SRC = {"modality": LEV / "MODALITY_HETEROGENEITY.json",
       "regret": CA / "dominion/E30C_REGRET_ANALYSIS.json",
       "frontier": LEV / "e32a/SYNTHETIC_FRONTIER.json"}
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "light": "#D9D9D9"}
BADGE = {"measured": ("Measured: E30C organiser receipt, aggregates", OI["blue"], "solid"),
         "math": ("Mathematical: exact, holds for every outcome", OI["black"], "dashed"),
         "synthetic": ("Synthetic training set: not physiology", OI["verm"], "dotted")}
MODS = ("EEG", "ECG", "EDA", "Respiration")


def load() -> dict:
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in SRC.items()}


def values(d: dict) -> dict:
    mh, rg, fr = d["modality"], d["regret"], d["frontier"]
    assert mh["source"]["sha256"] == rg["source"]["receipt_sha256"], "modality and regret use different receipts"
    k2 = {"receipt_sha256": rg["source"]["receipt_sha256"],
          "clean_gain_pct": {m: mh["modalities"][m]["clean_relative_improvement_pct"] for m in MODS},
          "max_regret": {a: rg["table"][a]["max_regret"] for a in rg["max_regret_ranking"]},
          "argmax_condition": {a: rg["table"][a]["argmax_regret"] for a in rg["max_regret_ranking"]}}
    pop, per = fr["a0"]["POP"]["clean"], fr["a0"]["PERSONAL"]["clean"]

    def retained(c):
        return (pop - c) / (pop - per)

    arms = {a: {"retained_clean_gain": retained(v["clean"]), "max_regret": v["max_regret"],
                "effective_parameters": v.get("effective_parameters")} for a, v in fr["arms"].items()}
    arms["POP"] = {"retained_clean_gain": 0.0, "max_regret": fr["a0"]["POP"]["max_regret"], "effective_parameters": 0}
    arms["PERSONAL"] = {"retained_clean_gain": 1.0, "max_regret": fr["a0"]["PERSONAL"]["max_regret"],
                        "effective_parameters": 0}
    k3 = {"generator": fr["generator"], "arms": arms,
          "global_path": [{"lam_g": p["lam_g"], "retained_clean_gain": retained(p["clean"]),
                           "max_regret": p["max_regret"]} for p in fr["curve"]],
          "anchor_example": {"anchor_error": 1.0, "budget": 0.1, "worst_excess": 1.1}}
    return {"K2": k2, "K3": k3}


def _style():
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "leviathan-k", "savefig.dpi": 300})


def badge(ax, kind, y=1.0):
    text, col, ls = BADGE[kind]
    ax.text(0.0, y, text, transform=ax.transAxes, fontsize=6.8, color=col, va="bottom", ha="left",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": col, "lw": 0.9, "ls": ls})


def save(fig, stem):
    for ext in ("png", "pdf", "svg"):
        meta = {"png": {"Software": None}, "pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}}[ext]
        fig.savefig(HERE / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.05, metadata=meta,
                    facecolor="white")
    svg = HERE / f"{stem}.svg"
    svg.write_bytes(svg.read_bytes().replace(b"\r\n", b"\n"))   # Matplotlib writes text-mode SVG; keep LF
    plt.close(fig)


def fig_k2(v):
    k = v["K2"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.6})
    g = [k["clean_gain_pct"][m] for m in MODS]
    a.bar(range(4), g, color=OI["blue"], width=0.6)
    for i, x in enumerate(g):
        a.text(i, x + 0.2, f"{x:.2f}%", ha="center", va="bottom", fontsize=7.5)
    a.set_xticks(range(4), MODS)
    a.set_ylim(0, 11.5)
    a.set_ylabel("Clean MAE reduction, PERSONAL vs POP (%)")
    a.set_title("a  Personalization gain differs by modality", loc="left", pad=16)
    badge(a, "measured")
    arms = list(k["max_regret"])[::-1]
    mr = [k["max_regret"][x] for x in arms]
    cols = [OI["green"] if x == "FIXED_SHRINK" else (OI["grey"] if x == "POP" else OI["sky"]) for x in arms]
    b.barh(range(len(arms)), mr, color=cols, height=0.62)
    for i, (x, m) in enumerate(zip(arms, mr)):
        b.text(m + 0.004, i, f"{m:.3f}  worst: {k['argmax_condition'][x]}", va="center", fontsize=7)
    b.set_yticks(range(len(arms)), arms)
    b.set_xlim(0, 0.40)
    b.set_xlabel("Max regret over CLEAN, SPIKE, SHIFT, SCALE3\n(equal-modality normalised MAE above the best arm)")
    b.set_title("b  Simple fixed shrinkage is the most robust arm", loc="left", pad=16)
    badge(b, "measured")
    fig.text(0.0, -0.13, "109 held sessions of an exposed population; synthetic perturbations of real sessions. "
             "Post hoc and descriptive: per-modality means do not recombine into the equal-modality endpoint, "
             "and nothing here selects a method.", fontsize=6.5, color=OI["grey"], wrap=True)
    save(fig, "k2_modality_robustness")


def fig_k3(v):
    k = v["K3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.45})
    r = [i / 100 for i in range(0, 121)]
    a.fill_between(r, [-x for x in r], r, color=OI["light"], lw=0)
    a.plot(r, r, color=OI["black"], lw=1.3, ls="--", label="worst case +r, at y = ŷ0 (tight)")
    a.plot(r, [-x for x in r], color=OI["black"], lw=0.8, ls=":", label="best case −r, at y = ŷ0 + d")
    ex = k["anchor_example"]
    a.plot([ex["budget"]], [ex["worst_excess"]], marker="X", ms=7, color=OI["verm"], ls="none")
    a.text(0.17, 1.19, "anchor off by 1, r = 0.1:\nexcess 1.1 (T5: not covered)",
           fontsize=6.3, color=OI["verm"], va="top")
    a.text(0.88, 0.05, "attainable\nrange", fontsize=6.5, color=OI["grey"], ha="center", va="bottom")
    a.axhline(0, color=OI["grey"], lw=0.5)
    a.set_xlim(0, 1.2)
    a.set_ylim(-1.25, 1.25)
    a.set_xlabel("Correction radius r (normalised units)")
    a.set_ylabel("Extra loss vs the fixed reference")
    a.set_title("a  What the budget guarantees", loc="left", pad=16)
    a.legend(loc="lower left", frameon=False, fontsize=6.3, handlelength=1.6)
    badge(a, "math")
    path = k["global_path"]
    b.plot([p["retained_clean_gain"] for p in path], [p["max_regret"] for p in path], color=OI["grey"], lw=0.9,
           label="global shrinkage path λ = 0 … 1")
    marks = {"POP": ("o", OI["grey"]), "PERSONAL": ("o", OI["black"]), "SHRINK_T": ("s", OI["sky"]),
             "CLIP_T": ("D", OI["blue"]), "MOD_T": ("^", OI["purple"]), "PP_T": ("v", OI["orange"]),
             "PPC_T": ("P", OI["verm"])}
    off = {"POP": (5, 2), "SHRINK_T": (-34, 6), "CLIP_T": (5, -9), "MOD_T": (5, -3), "PP_T": (-12, -11),
           "PPC_T": (5, 3)}
    top = 0.036
    for name, (mk, col) in marks.items():
        p = k["arms"][name]
        x, y = p["retained_clean_gain"], p["max_regret"]
        if y > top:
            b.annotate(f"{name}: {y:.3f}\n(off scale)", (x, top), xytext=(x - 0.05, top - 0.008), fontsize=6.5,
                       color=col, ha="right", arrowprops={"arrowstyle": "->", "color": col, "lw": 0.8})
            continue
        b.plot(x, y, marker=mk, color=col, ms=6, ls="none", mec="white", mew=0.5)
        b.annotate(name, (x, y), xytext=off[name], textcoords="offset points", fontsize=6.5, color=col)
    b.axhline(0, color=OI["grey"], lw=0.5)
    b.set_ylim(-0.006, top)
    b.set_xlabel("Retained clean gain (POP = 0, PERSONAL = 1)")
    b.set_ylabel("Training max regret (signed family)")
    b.set_title("b  Robustness vs retained value", loc="left", pad=16)
    b.legend(loc="lower left", frameon=False, fontsize=6.3)
    badge(b, "synthetic")
    gen = k["generator"]["signal_by_modality"]
    fig.text(0.0, -0.17, "a: the equal-modality weights sum to 1, so with a uniform radius r the tight worst case is r (T2), for every observed target mask (T6).\n"
             "b: one declared synthetic training set (80 sessions; personal signal "
             + ", ".join(f"{m} {s}" for m, s in gen.items()) + "). Training values, not held-out evidence. "
             "Retained gain above 1 means a lower clean MAE than PERSONAL. "
             "E32A (PPC_T vs CLIP_T) is frozen and has not been run on HABS data.", fontsize=6.5, color=OI["grey"],
             wrap=True)
    save(fig, "k3_bounded_personalization")


if __name__ == "__main__":
    vals = values(load())
    out = HERE / "KEY_FIGURE_VALUES.json"
    if "--check" in sys.argv:
        ok = json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(vals))
        print("key figure values", "OK" if ok else "DIFFER")
        sys.exit(0 if ok else 1)
    _style()
    fig_k2(vals)
    fig_k3(vals)
    out.write_bytes((json.dumps(vals, indent=1) + "\n").encode("utf-8"))
    print("wrote k2_modality_robustness, k3_bounded_personalization, KEY_FIGURE_VALUES.json")
