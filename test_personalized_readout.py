import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import personalized_readout_study as study


class PersonalizedReadoutChecks(unittest.TestCase):
    def test_zero_signal_recovers_hierarchical_control_and_query_blinding(self):
        rng=np.random.default_rng(817);rows=[]
        for pid in range(5):
            for i in range(18):rows.append({'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':rng.uniform(1,9),'video':str(i)})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('4')];valid=frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        base=study.median_prior(train,valid,'intended_emotion')
        for name in study.READOUTS:valid[name]=base
        with threadpool_limits(limits=1):a=study.predict(train,valid);prior=study.hierarchy.fit_prior(train,'latent_0.5')
        expected=np.clip(base[10:]+study.hierarchy.conditional_adjustment(prior,valid,valid.rating_arousal.iloc[:10].to_numpy()-base[:10],True),1,9)
        for pred in a.values():np.testing.assert_allclose(pred,expected,atol=1e-12)
        for name in study.READOUTS:valid[name]+=rng.normal(size=len(valid))
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=study.predict(train,valid);b=study.predict(train,blind)
        corrupted=train.copy()
        for name in study.READOUTS:corrupted[name]=rng.normal(size=len(train))*1000
        with threadpool_limits(limits=1):c=study.predict(corrupted,valid)
        self.assertEqual(len(a),10)
        for name in a:
            np.testing.assert_array_equal(a[name],b[name]);np.testing.assert_array_equal(a[name],c[name])
            self.assertTrue(np.isfinite(a[name]).all())


if __name__=='__main__':unittest.main()
