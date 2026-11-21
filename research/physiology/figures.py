"""Render aggregate C1 verification plots without row-level data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(result, directory: Path):
    if (result.get("experiment")!="reserved_C1_Day_2_conditional_physiology" or
        result.get("mode") not in ("predictions","statistics") or result.get("official_score") is not None):
        raise ValueError("Expected the verified C1 reproduction summary")
    directory.mkdir(parents=True,exist_ok=True)
    overall = result["results"]["overall"]
    changes = result["results"]["within_video"]
    fig, ax = plt.subplots(figsize=(6.5,3.3),layout="constrained")
    ax.barh(["Adaptive","Full","Common"], [overall["mae"][a] for a in ("D","B","A")],
            color=["#087d75","#194782","#637695"])
    ax.set_xlabel("Overall normalized physiological MAE")
    ax.set_title("Reserved C1 · 31 recorded IDs · 1,088 matched queries")
    ax.spines[["top","right","left"]].set_visible(False)
    fig.savefig(directory/"reserved_mae.png",dpi=180,metadata={"Software":"Team 30 aggregate renderer"})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5,3.3),layout="constrained")
    for i, e in enumerate((overall["paired"]["B-D"],changes["paired"]["A-D"])):
        ax.hlines(i,*e["ci95"],color="#087d75",linewidth=2.5)
        ax.plot(e["gain"],i,"o",color="#087d75")
    ax.axvline(0,ls="--",lw=1,color="#647690")
    ax.set_yticks([0,1],["Overall · full minus adaptive","Changes · common minus adaptive"])
    ax.set_ylim(1.55,-.55)
    ax.set_xlabel("Paired physiological MAE gain with 95% recorded-ID interval")
    ax.set_title("Same reserved C1 queries")
    ax.spines[["top","right","left"]].set_visible(False)
    fig.savefig(directory/"paired_controls.png",dpi=180,metadata={"Software":"Team 30 aggregate renderer"})
    plt.close(fig)
