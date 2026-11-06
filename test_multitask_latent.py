import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from modal_study import GROUPS
from multitask_latent_study import predict


class MultitaskChecks(unittest.TestCase):
    def test_auxiliary_labels_are_training_only(self):
        rng=np.random.default_rng(412);rows=[]
        for pid in range(5):
            for i in range(18):
                rows.append({**dict(zip(GROUPS['all'],rng.normal(size=len(GROUPS['all'])))),
                    'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                    'video':str(i),'fm_index':len(rows),'rating_arousal':rng.uniform(1,9),'aux_valence':rng.uniform(1,9)})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('4')]
        valid=frame.loc[frame.participant_id.eq('4')].reset_index(drop=True);blind=valid.copy()
        blind.aux_valence=np.nan;blind.loc[10:,'rating_arousal']=np.nan
        embeddings=rng.normal(size=(len(frame),40))
        with threadpool_limits(limits=1):a=predict(train,valid,embeddings);b=predict(train,blind,embeddings)
        no_ratings=valid.copy();no_ratings.rating_arousal=np.nan;no_ratings.aux_valence=np.nan
        with threadpool_limits(limits=1):c=predict(train,no_ratings,embeddings)
        for setting in a:
            self.assertEqual(len(a[setting]),33)
            for name in a[setting]:
                np.testing.assert_allclose(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())
                self.assertTrue(((a[setting][name]>=1)&(a[setting][name]<=9)).all())
        for name in a['zero']:np.testing.assert_allclose(a['zero'][name],c['zero'][name])


if __name__=='__main__':unittest.main()
