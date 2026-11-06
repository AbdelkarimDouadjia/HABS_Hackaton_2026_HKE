import importlib.util
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_eegnet_study as study


@unittest.skipUnless(importlib.util.find_spec('torch'),'Waveform tests require the isolated Torch environment')
class WaveformChecks(unittest.TestCase):
    def test_learns_frequency_signal_and_replays_deterministically(self):
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu';rng=np.random.default_rng(981);t=np.arange(256)/250
        y=np.where(np.arange(64)%2,1.,-1.)[:,None]
        x=np.stack([(.1*np.sin(2*np.pi*(8 if value<0 else 22)*t+rng.uniform(0,6.28)))[None,:]*rng.uniform(.7,1.3,size=(4,1))+
                    rng.normal(scale=.005,size=(4,len(t))) for value in y[:,0]]).astype('float32')
        a,loss,s=study.fit_network(x,x,y,np.ones(len(y)),epochs=80,device=device)
        b,_,r=study.fit_network(x,x,y,np.ones(len(y)),epochs=80,device=device)
        self.assertLess(loss[-1],loss[0]*.5);self.assertLess(np.mean(abs(a-y)),.4)
        np.testing.assert_array_equal(a,b)
        for key in s:self.assertTrue(torch.equal(s[key],r[key]))

    def test_query_targets_are_hidden_and_missing_eeg_falls_back(self):
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu';rng=np.random.default_rng(864);rows=[]
        columns=study.scalar.GROUPS['metadata']
        for pid in range(6):
            for i in range(18):rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy','video':str(i),
                'rating_arousal':rng.uniform(1,9),'aux_valence':rng.uniform(1,9),'tensor_index':len(rows),'tensor_quality':1.})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('5')];valid=frame.loc[frame.participant_id.eq('5')].reset_index(drop=True)
        arrays=rng.normal(scale=.1,size=(len(frame),4,256)).astype('float32');blind=valid.copy()
        blind.loc[10:,'rating_arousal']=np.nan;blind.aux_valence=np.nan
        with threadpool_limits(limits=1):a,_=study.predict(train,valid,arrays,epochs=2,device=device);b,_=study.predict(train,blind,arrays,epochs=2,device=device)
        self.assertEqual(len(a['zero']),12);self.assertEqual(len(a['ten_ratings']),37)
        for setting in a:
            for name in a[setting]:np.testing.assert_array_equal(a[setting][name],b[setting][name])
        missing=valid.copy();missing.tensor_quality=0.
        with threadpool_limits(limits=1):c,_=study.predict(train,missing,arrays,epochs=2,device=device)
        for name,pred in c['ten_ratings'].items():
            if name.startswith('eegnet_'):
                control='offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style'
                np.testing.assert_array_equal(pred,c['ten_ratings'][control])


if __name__=='__main__':unittest.main()
