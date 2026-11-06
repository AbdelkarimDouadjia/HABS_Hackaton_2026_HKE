"""Aggregate figure for the frozen offline-calibration confirmation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/allocation_confirmation'


def run():
    assert json.loads((OUT / 'independent_verification.json').read_text())['passed']
    summary = json.loads((OUT / 'summary.json').read_text())
    scores = pd.read_csv(OUT / 'test_scores.csv').pivot(index='participant_id', columns='model', values='mae')
    delta = (scores[summary['reference']] - scores[summary['candidate']]).to_numpy()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), gridspec_kw={'width_ratios': [1, 1.25]})
    fig.subplots_adjust(top=.75, bottom=.26, wspace=.43)
    fig.suptitle('Frozen cohort-3 test: offline calibration', x=.08, ha='left', y=.97, fontsize=15, fontweight='bold')
    fig.text(.08, .86, '8 held-out IDs  |  99 identical query trials  |  ten known ratings per procedure', color='#505b65', fontsize=10)
    colors = ['#7b8794', '#187d70']
    values = [summary['reference_mae'], summary['candidate_mae']]
    axes[0].bar([0, 1], values, color=colors, width=.58)
    axes[0].set_xticks([0, 1], ['First 10\nchronological', 'Selected 10\ncoverage'])
    axes[0].set_ylim(0, 2.05)
    axes[0].set_ylabel('Mean absolute error (ID macro average)')
    axes[0].set_title('Lower prediction error', loc='left', pad=12)
    for index, value in enumerate(values):
        axes[0].text(index, value + .045, f'{value:.3f}', ha='center', fontweight='bold')
    axes[0].text(.5, 1.91, f"{summary['relative_gain']:.1%} lower MAE", ha='center', color='#126357', fontweight='bold')
    axes[0].grid(axis='y', color='#e6eaed', linewidth=.7)
    axes[0].set_axisbelow(True)
    ax = axes[1]
    jitter = np.random.default_rng(17).uniform(.05, .5, len(delta))
    ax.axvline(0, color='#a0a8af', linewidth=1, linestyle='--')
    ax.scatter(delta, jitter, c=np.where(delta > 0, '#187d70', '#7b8794'), s=45, zorder=3)
    gain, low, high = summary['gain'], summary['ci_low'], summary['ci_high']
    ax.errorbar(gain, -.35, xerr=[[gain - low], [high - gain]], fmt='D', color='#124f64',
        capsize=5, markersize=6, linewidth=1.5, zorder=4)
    ax.set_yticks([])
    ax.set_ylim(-.7, .95)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.set_xlabel('MAE reduction: first 10 minus selected 10')
    ax.set_title('Paired change across held-out IDs', loc='left', pad=12)
    ax.text(.02, .88, f"{summary['improved_ids']}/{summary['ids']} IDs improved; each dot is one ID", transform=ax.transAxes, fontsize=9)
    ax.text(.02, .02, f'Mean {gain:.3f}; bootstrap 95% interval [{low:.3f}, {high:.3f}]', transform=ax.transAxes, fontsize=8.5)
    fig.text(.08, .12, 'Offline setting: selected ratings may come from later in the session.', fontsize=9, color='#505b65')
    fig.text(.08, .065, 'Primary procedures use prespecified noise profiles; crossed controls are reported separately.', fontsize=9, color='#505b65')
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'heldout_comparison.{suffix}', dpi=180, facecolor='white')
    plt.close(fig)
    print('Saved aggregate confirmation PNG and PDF.')


if __name__ == '__main__':
    run()
