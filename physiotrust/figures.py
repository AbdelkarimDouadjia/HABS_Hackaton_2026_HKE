"""Draw the three figures of the paper from results.json."""

import logging

import matplotlib
import numpy as np

from .analysis import BUDGETS
from .signals import AFTER, BEFORE, CURVE_HZ, MEASURES, SIGNALS

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)      # Segoe UI is only on Windows
import matplotlib.pyplot as plt  # noqa: E402

LEVEL, REACTION, INK, MUTED, FAINT = "#257de0", "#f47230", "#191919", "#666666", "#d9d9d9"
COLOUR = {"levels": LEVEL, "reactions": REACTION}
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "axes.titlesize": 9.5,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.constrained_layout.use": True,
}
NAMES = {"brain": "Brain: alpha share", "heart": "Heart rate", "skin": "Skin conductance", "breathing": "Breathing depth"}
UNITS = {"brain": "dB", "heart": "beats/min", "skin": "%", "breathing": "%"}


def average_response(results):
    """Figure 1: how each signal moves, on average, when a video starts."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05))
    time = np.arange((BEFORE + AFTER) * CURVE_HZ) / CURVE_HZ - BEFORE
    for ax, signal in zip(axes, SIGNALS):
        curve = {k: np.array(v) for k, v in results["average_response"][signal].items()}
        if UNITS[signal] == "%":                     # these two curves are logarithms
            curve = {k: 100 * np.expm1(v) for k, v in curve.items()}
        ax.axvspan(0, AFTER, color="#f3f3f3", lw=0)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.fill_between(time, curve["low"], curve["high"], color=REACTION, alpha=0.25, lw=0)
        ax.plot(time, curve["value"], color=REACTION, lw=1.8)
        ax.set(title=NAMES[signal], xticks=[-5, 0, 5, 10], xlim=(-BEFORE, AFTER), ylabel=f"change ({UNITS[signal]})")
    fig.supxlabel("seconds from the start of the video (shaded: video playing)", fontsize=9)
    return fig


def pairs(results):
    """Figure 2: how different two clips are, depending on what they share."""
    similar = "same video, similar feelings"
    raw = results["pairs"]["distance_percent"]
    centred = results["robustness"]["each person's average removed"]
    rows = [("Same person,\ndifferent videos", raw, "same person, other video"),
            ("Different people, same video,\ndifferent feelings", raw, "same video, different feelings"),
            ("Different people, same video,\nsimilar feelings", raw, similar),
            ("Similar feelings, after removing\neach person’s average", centred, similar)]
    fig, ax = plt.subplots(figsize=(6.6, 2.65))
    ax.axvline(100, color=INK, lw=1)
    ax.text(100, -0.62, "two people,\ntwo videos", ha="center", va="bottom", fontsize=8.5, color=INK)
    for part, shift in (("levels", -0.17), ("reactions", 0.17)):
        for y, (_, source, kind) in enumerate(rows):
            d = source[part][kind]
            ax.plot([d["low"], d["high"]], [y + shift] * 2, color=COLOUR[part], lw=2, solid_capstyle="round")
            ax.plot(d["value"], y + shift, "o" if part == "levels" else "s", color=COLOUR[part], ms=6.5,
                    mec="white", mew=1, label=part.capitalize() if y == 0 else None)
            ax.annotate(f"{d['value']:.0f}%", (d["low"], y + shift), (-5, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5)
    ax.set(yticks=range(len(rows)), yticklabels=[name for name, _, _ in rows], xlim=(0, 115), ylim=(3.5, -0.55),
           xlabel="difference between two clips (100% = nothing in common)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(frameon=False, loc="lower left", handletextpad=0.3)
    return fig


def learning(results):
    """Figure 3: error after a few clips from a new person, and the gain for each measure."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), width_ratios=[1.15, 1])
    new = results["new_person"]
    left.axhline(100, color=MUTED, lw=0.7)
    for part, marker in (("levels", "o"), ("reactions", "s")):
        for version, line in (("own clips", "-"), ("somebody else's clips", ":")):
            d = [new[part].get(f"{version}, {k} clips", new[part]["own clips"]) for k in BUDGETS]
            value, low, high = (100 - np.array([x[key] for x in d]) for key in ("value", "high", "low"))
            own = version == "own clips"
            left.fill_between(BUDGETS, low, high, color=COLOUR[part], alpha=0.2 if own else 0.08, lw=0)
            left.plot(BUDGETS, value, line, color=COLOUR[part], lw=1.8, marker=marker if own else None, ms=5,
                      mec="white", mew=0.8)
            text = f"{part.capitalize()}, {'own' if own else 'somebody else’s'} clips"
            shift = {("levels", True): 11, ("levels", False): -15, ("reactions", True): -12, ("reactions", False): 7}
            left.annotate(text, (10, value[-1]), (0, shift[part, own]), textcoords="offset points", ha="right",
                          va="center" if part == "reactions" else "baseline", fontsize=8.5)
    left.set(title="Error when predicting later clips", xlabel="clips used to learn the new person",
             ylabel="error (% of average viewer)", xticks=BUDGETS)
    right.axvline(0, color=MUTED, lw=0.7)
    for y, m in enumerate(MEASURES):
        d = new["each_measure"][m]["drop_percent_after_5_clips"]
        part = "levels" if y < 4 else "reactions"
        right.plot([d["low"], d["high"]], [y, y], color=COLOUR[part], lw=2, solid_capstyle="round")
        right.plot(d["value"], y, "o" if y < 4 else "s", color=COLOUR[part], ms=6.5, mec="white", mew=1)
    right.set(title="Drop in error after five clips", xlabel="% lower error than the average viewer", ylim=(7.6, -0.6),
              yticks=range(8), yticklabels=[f"{m.split('_')[0].capitalize()} {m.split('_')[1]}" for m in MEASURES])
    right.tick_params(axis="y", length=0, labelcolor=INK)
    return fig


def draw_all(results, out_dir):
    with plt.rc_context(STYLE):
        for name, draw in (("figure1_average_response", average_response), ("figure2_pairs", pairs),
                           ("figure3_learning", learning)):
            fig = draw(results)
            for kind in ("png", "pdf"):
                fig.savefig(out_dir / f"{name}.{kind}")
            plt.close(fig)
