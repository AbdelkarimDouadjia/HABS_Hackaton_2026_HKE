"""Create pilot figures and paired participant-level comparisons from saved results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(folder, study_label="Exploratory pilot"):
    summary = pd.read_csv(folder / "summary.csv")
    folds = pd.read_csv(folder / "fold_metrics.csv")
    trials = pd.read_csv(folder / "trial_features.csv")
    target = "Quality-gated fusion"
    paired = []
    for (protocol, missing), group in folds.groupby(["protocol", "missing_gsr_fraction"]):
        table = group.pivot(index="participant_id", columns="model", values="mae")
        for model in table.columns.drop(target):
            delta = (table[model] - table[target]).to_numpy()
            rng = np.random.default_rng(42)
            means = rng.choice(delta, size=(2000, len(delta)), replace=True).mean(axis=1)
            paired.append({"protocol": protocol, "missing_gsr_fraction": missing, "baseline": model,
                           "baseline_minus_gated_mae": delta.mean(), "bootstrap_low": np.quantile(means, .025),
                           "bootstrap_high": np.quantile(means, .975), "participants": len(delta)})
    pd.DataFrame(paired).to_csv(folder / "paired_comparisons.csv", index=False)
    strict = summary.loc[summary.protocol == "participant_and_video"]
    names = ["Training median", "EEG only", "GSR only", "Early fusion", "Early fusion + dropout",
             "Equal late fusion", target]
    colors = ["#93999d", "#294b67", "#43867b", "#788b9c", "#776c98", "#b49b6c", "#c45b2b"]
    natural = strict.loc[strict.missing_gsr_fraction == 0].set_index("model").loc[names]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    means = natural.participant_macro_mae.to_numpy()
    axes[0].barh(names, means, color=colors)
    axes[0].errorbar(means, np.arange(len(names)),
                     xerr=np.vstack([means - natural.bootstrap_low, natural.bootstrap_high - means]),
                     fmt="none", color="#333333", capsize=3)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Mean absolute error (arousal points; lower is better)",
                title="Natural data · participant + video holdout")
    for name in ("Training median", "EEG only", "Early fusion", "Early fusion + dropout", target):
        group = strict.loc[strict.model == name].sort_values("missing_gsr_fraction")
        axes[1].plot(group.missing_gsr_fraction * 100, group.participant_macro_mae,
                     marker="o", label=name, color=colors[names.index(name)])
    axes[1].set(xlabel="Test trials with GSR removed (%)", ylabel="Participant-macro MAE",
                xticks=[0, 25, 50, 100], title="Controlled GSR unavailability")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is axes[0] else "y", alpha=.15)
        ax.set_axisbelow(True)
    count = folds.participant_id.nunique()
    fig.suptitle(f"{study_label} · {count} test participant IDs · fixed baselines", fontsize=13)
    fig.savefig(folder / "pilot_performance.png", dpi=180)
    plt.close(fig)
    labelled = trials.loc[trials.rating_arousal.notna() & trials.participant_id.isin(folds.participant_id.unique())].copy()
    quality = labelled.groupby("participant_id")[["eeg_quality", "gsr_quality"]].agg(lambda x: (x > 0).mean())
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    x = np.arange(len(quality))
    ax.bar(x - .18, quality.eeg_quality * 100, .35, label="EEG available", color="#294b67")
    ax.bar(x + .18, quality.gsr_quality * 100, .35, label="GSR available", color="#43867b")
    ax.set(xticks=x, xticklabels=quality.index, ylim=(0, 112), ylabel="Rated trials passing quality heuristic (%)",
           title="Availability audit · heuristic flags, not validated quality labels")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "sensor_availability.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/pilot"))
    plot_results(parser.parse_args().out)
