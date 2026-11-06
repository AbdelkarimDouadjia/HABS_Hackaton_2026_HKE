"""Plot audited, matched 68-ID physiological-benchmark comparisons."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def snapshot():
    locations={'Scalar multimodal':'expanded_pool/modal','Regional frozen EEG':'regional_eegfm/cpu/expanded68',
               'Personal signal weighting':'personalized_readout',
               'Bounded rating distributions':'response_distribution',
               'Neural EEG / fusion':'neural_readout/expanded68','Event-related EEG':'erp/study'}
    rows=[];reference=None
    for family,folder in locations.items():
        out=ROOT/'out'/folder
        if not (out/'verification.json').exists():continue
        verification=json.loads((out/'verification.json').read_text());assert verification['passed'] and not verification['fresh_test_opened']
        assert verification['development_ids']==68 and verification['development_trials']==3244
        scores=pd.read_csv(out/'development_cv.csv');scores=scores.loc[scores.setting.eq('ten_ratings')]
        baseline=scores.loc[scores.model.eq('hierarchical_style')].set_index('participant_id').sort_index()
        assert len(baseline)==68 and not baseline.index.duplicated().any()
        if reference is None:reference=baseline
        else:
            np.testing.assert_array_equal(baseline.index,reference.index)
            np.testing.assert_array_equal(baseline.query_rows,reference.query_rows)
            np.testing.assert_allclose(baseline.mae,reference.mae,atol=1e-8)
        if family=='Scalar multimodal':eligible=scores.model.str.startswith(('fusion_','new_'))
        elif family=='Regional frozen EEG':eligible=scores.model.str.startswith(('middle_','final_','combined_'))
        elif family=='Personal signal weighting':eligible=scores.model.ne('hierarchical_style')
        elif family=='Bounded rating distributions':eligible=scores.model.str.startswith('distribution_')
        elif family=='Event-related EEG':eligible=scores.model.str.startswith(('raw_','aligned_'))
        else:eligible=scores.model.str.startswith(('pooled_','regional_','fusion_'))
        model=scores.loc[eligible].groupby('model').mae.mean().idxmin()
        candidate=scores.loc[scores.model.eq(model)].set_index('participant_id').reindex(baseline.index)
        assert candidate.query_rows.eq(baseline.query_rows).all()
        d=(baseline.mae-candidate.mae).to_numpy();boot=np.random.default_rng(20261112).integers(0,len(d),size=(10000,len(d)))
        lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
        rows.append({'family':family,'selected_model':model,'candidate_mae':candidate.mae.mean(),'baseline_mae':baseline.mae.mean(),
                     'gain':d.mean(),'ci_low':lo,'ci_high':hi,'improved_ids':int((d>1e-12).sum()),'ids':len(d),
                     'calibration_ratings':10,'independent_confirmation':False})
    assert rows,'No audited experiments are available'
    out=ROOT/'out/research_snapshot';out.mkdir(parents=True,exist_ok=True);table=pd.DataFrame(rows)
    table.to_csv(out/'matched_comparisons.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,max(4.5,1.1*len(table)+1)));color='#176f78';y=np.arange(len(table));m=table.gain.to_numpy()
    ax.errorbar(m,y,xerr=np.vstack([m-table.ci_low.to_numpy(),table.ci_high.to_numpy()-m]),fmt='o',color=color,capsize=4,markersize=7)
    ax.axvline(0,color='#687682',linewidth=1);ax.set_yticks(y,table.family);ax.invert_yaxis()
    ax.set_xlabel('MAE reduction versus hierarchical rating-style baseline (positive is better)')
    ax.set_title('Development only: 68 IDs, matched physiological-window queries',loc='left',pad=18)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.text(.02,.02,'Best observed candidate per family; selected bootstrap intervals are descriptive. Reserved 32 IDs remain untouched.',fontsize=8,color='#48545c')
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(out/'matched_comparisons.png',dpi=170);plt.close(fig)
    print(table.to_string(index=False))


if __name__=='__main__':snapshot()
