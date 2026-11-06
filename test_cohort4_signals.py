import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_signal_study as study


class Cohort4SignalChecks(unittest.TestCase):
    def test_targets_do_not_enter_signals_and_unavailable_rows_keep_context_fallback(self):
        rng=np.random.default_rng(982);rows=[]
        for pid in range(6):
            for i in range(18):rows.append({**dict(zip(study.data.FEATURES,rng.normal(size=len(study.data.FEATURES)))),
                **dict(zip(study.data.TIMING,[10.2,i/17,i%4])),
                'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy','rating_arousal':rng.uniform(1,9),'video':str(i),'cohort':4})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('5')];valid=frame.loc[frame.participant_id.eq('5')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=study.predict(train,valid);b=study.predict(train,blind)
        self.assertEqual(len(a['zero']),22);self.assertEqual(len(a['ten_ratings']),57)
        for setting in a:
            for name in a[setting]:np.testing.assert_array_equal(a[setting][name],b[setting][name])
        changed=valid.copy();changed.rating_arousal=10-changed.rating_arousal
        with threadpool_limits(limits=1):c=study.predict(train,changed)
        for name in a['zero']:np.testing.assert_array_equal(a['zero'][name],c['zero'][name])
        missing=valid.copy();missing.loc[[12,14],study.data.FEATURES]=np.nan;missing.loc[[12,14],study.data.QUALITY]=0.
        with threadpool_limits(limits=1):d=study.predict(train,missing)
        for name,pred in d['ten_ratings'].items():
            if name.startswith(('eeg_','eda_','cardio_pupil_','fusion_')):
                control='offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style'
                np.testing.assert_array_equal(pred[[2,4]],d['ten_ratings'][control][[2,4]])


if __name__=='__main__':unittest.main()
