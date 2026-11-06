import importlib.util
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import neural_readout_study as study


@unittest.skipUnless(importlib.util.find_spec('torch'),'Neural checks require the isolated Torch environment')
class NeuralChecks(unittest.TestCase):
    def test_missing_signal_uses_context_fallback(self):
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        rng=np.random.default_rng(64);rows=[]
        for pid in range(5):
            for i in range(18):rows.append({'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':rng.uniform(1,9),'aux_valence':rng.uniform(1,9),'video':str(i),'neural_index':len(rows)})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('4')];valid=frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        arrays={'pooled':rng.normal(size=(len(frame),8))};arrays['pooled'][valid.neural_index.to_numpy()]=np.nan
        with threadpool_limits(limits=1):result,_=study.predict(train,valid,arrays,epochs=2,device=device)
        for name,pred in result['zero'].items():np.testing.assert_array_equal(pred,result['zero']['intended_median'])
        for name,pred in result['ten_ratings'].items():
            if name.startswith('pooled_'):
                control='hierarchical_style' if name.endswith('_hierarchical') else 'category_noise1'
                np.testing.assert_array_equal(pred,result['ten_ratings'][control])

    def test_synthetic_signal_is_learned_deterministically(self):
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        rng=np.random.default_rng(7);x=rng.normal(size=(256,6));y=(x[:,0]-x[:,1])[:,None]
        a,loss=study.fit_network(x,x,y,np.ones(len(x)),epochs=80,device=device)
        b,_=study.fit_network(x,x,y,np.ones(len(x)),epochs=80,device=device)
        self.assertLess(loss[-1],loss[0]*.5);self.assertLess(np.mean(abs(a-y)),np.mean(abs(y))*.5)
        np.testing.assert_array_equal(a,b)

    def test_query_targets_and_auxiliary_labels_are_inaccessible(self):
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        rng=np.random.default_rng(48);rows=[]
        for pid in range(5):
            for i in range(18):rows.append({'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':rng.uniform(1,9),'aux_valence':rng.uniform(1,9),'video':str(i),'neural_index':len(rows)})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('4')];valid=frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        arrays={'pooled':rng.normal(size=(len(frame),16))};blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan;blind.aux_valence=np.nan
        with threadpool_limits(limits=1):a,_=study.predict(train,valid,arrays,epochs=2,device=device);b,_=study.predict(train,blind,arrays,epochs=2,device=device)
        blind.rating_arousal=np.nan
        with threadpool_limits(limits=1):d,_=study.adjustments(train,blind,arrays,epochs=2,device=device)
        base=study.median_prior(train,blind,'intended_emotion')
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())
        for name,delta in d.items():np.testing.assert_array_equal(a['zero'][name+'_b1'],np.clip(base+delta,1,9))


if __name__=='__main__':unittest.main()
