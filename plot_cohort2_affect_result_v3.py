"""Display only completed, independently verified development comparisons."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort2_stimulus_affect'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert json.loads((OUT/'finisher_sequence_state_v2.json').read_text())['stage'] == 'completed_report_only_v2'
    proof = json.loads((OUT/'independent_verification_v2.json').read_text())
    assert proof['passed'] and proof['new_predictions_refit_and_independently_verified'] == 784264
    audit = json.loads((OUT/'independent_prediction_verification.json').read_text())
    assert audit['passed']
    for name, expected in audit['immutable_prediction_artifacts_sha256'].items():
        assert sha(OUT/name) == expected
    choices = json.loads((OUT/'development_selection_v2.json').read_text())
    labels = ['First ten ratings', 'Offline selected ten ratings']
    keys = ['chronological10_full', 'offline10_common']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),sharex=True)
    for ax, key, label in zip(axes,keys,labels):
        c = choices[key]
        value = c['gain']
        assert c['ci_low'] <= value <= c['ci_high'] and c['ids'] == 68
        ax.axvline(0,color='#86909a',linewidth=1)
        ax.errorbar([value],[0],xerr=np.asarray([[value-c['ci_low']],[c['ci_high']-value]]),
            fmt='o',color='#176b79' if value>0 else '#ae473b',capsize=5,markersize=7)
        ax.set_ylim(-1,1)
        ax.set_yticks([])
        ax.set_title(label,pad=15)
        ax.set_xlabel('MAE reduction versus strongest control')
        ax.text(.5,.83,f"Affect {c['model_mae']:.4f}  |  Control {c['baseline_mae']:.4f}",transform=ax.transAxes,ha='center')
        ax.text(.5,.13,f"{c['relative_gain']:+.2%} error reduction; {c['improved_ids']}/68 IDs improve",transform=ax.transAxes,ha='center')
        ax.grid(axis='x',alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.suptitle('Fixed affect features: 68-ID development results',fontsize=15,y=.98)
    fig.text(.5,.025,'Selected on development data; paired intervals are descriptive. Reserved participant outcomes remain unopened.',
        ha='center',fontsize=9,color='#4d555d')
    fig.tight_layout(rect=(0,.07,1,.91),w_pad=3)
    figure = OUT/'development_comparison_v3.png'
    if figure.exists():
        raise FileExistsError('Keep report artifacts immutable')
    fig.savefig(figure,dpi=180,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    with (OUT/'figure_provenance_v3.json').open('x') as stream:
        json.dump({'plot_source_sha256':sha(Path(__file__)), 'figure_sha256':sha(figure),
            'selection_sha256':sha(OUT/'development_selection_v2.json'),
            'independent_proof_sha256':sha(OUT/'independent_verification_v2.json'),
            'prediction_artifacts_verified':True,'new_outcomes_read':False},stream,indent=2)
    print(figure)


if __name__ == '__main__':
    main()
