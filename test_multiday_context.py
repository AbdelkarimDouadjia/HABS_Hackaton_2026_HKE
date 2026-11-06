import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from multiday_context_study import training_pool,predict,video_key


class MultidayChecks(unittest.TestCase):
    def test_original_person_and_video_exclusions_precede_session_regrouping(self):
        rows=[]
        for pid in range(5):
            for day in [1,2]:
                for i in range(18):rows.append({'participant_id':str(pid),'day':day,'intended_emotion':'fear' if i%2 else 'joy',
                    'video':'shared' if i==0 else str(pid)+'_'+str(i),'rating_arousal':float((pid+i)%8+1)})
        f=pd.DataFrame(rows);day1=f.loc[f.day.eq(1)];extra=f.loc[f.day.eq(2)];valid=day1.loc[day1.participant_id.eq('4')].reset_index(drop=True)
        train=training_pool(day1,extra,valid,'multiday_session')
        self.assertFalse(train.source_participant_id.eq('4').any());self.assertFalse(train.video.eq('shared').any())
        self.assertTrue(train.participant_id.str.contains('_day').all());self.assertEqual(train.source_participant_id.nunique(),4)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=predict(train,valid);b=predict(train,blind)
        for name in a:np.testing.assert_allclose(a[name],b[name],atol=1e-10)

    def test_video_aliases_are_normalized_for_exclusion(self):
        self.assertEqual(video_key(pd.Series(['Dir/Clip.MP4',r'Dir\Clip.mp4'])).tolist(),['clip.mp4','clip.mp4'])


if __name__=='__main__':unittest.main()
