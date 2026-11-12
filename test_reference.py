import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from frozen_reference import reference_predict
from reference_model import KEYS,CONTEXT,fit_reference,infer_reference
from process import process,audit_predictions


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(31)
        self.train=pd.DataFrame({'participant_id':np.repeat(['s1','s2','s3','s4'],15),'day':1,
            'start_marker':np.arange(60),'video':['train'+str(i) for i in range(60)],
            'intended_emotion':np.tile(['joy','sadness'],30),'pre_theme':np.tile(['a','b','c'],20),
            'rating_arousal':rng.uniform(1,9,60)})
        self.query=pd.DataFrame({'participant_id':['held']*3,'day':1,'start_marker':[900,901,902],
            'video':['query_a','query_b','query_c'],'intended_emotion':['joy','sadness','joy'],'pre_theme':['a','new',None]})

    def test_exact_frozen_function_parity_and_unknown_theme_fallback(self):
        prediction=infer_reference(fit_reference(self.train),self.query)
        np.testing.assert_allclose(prediction,reference_predict(self.train,self.query),rtol=0,atol=1e-12)

    def test_actual_entrypoint_target_free_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';out=root/'out';data.mkdir()
            self.train.to_csv(data/'train.csv',index=False);self.query.to_csv(data/'queries.csv',index=False)
            (data/'team30_run.json').write_text(json.dumps({'mode':'authorized_fixture_inference',
                'training_file':'train.csv','query_file':'queries.csv','authorized_training_ids':self.train.participant_id.unique().tolist()}))
            process(data,out)
            p=pd.read_csv(out/'predictions.csv');audit_predictions(self.query,p)
            np.testing.assert_allclose(p.prediction,reference_predict(self.train,self.query),rtol=0,atol=1e-12)
            self.assertIsNone(json.loads((out/'summary.json').read_text())['official_score'])
            self.assertNotIn('rating_arousal',p)

    def test_query_target_and_derived_labels_rejected(self):
        for column in ['rating_arousal','final_emotion_label','target','arousal_score']:
            query=self.query.copy();query[column]=1
            with self.assertRaises(ValueError):infer_reference(fit_reference(self.train),query)

    def test_duplicate_keys_and_missing_context_rejected(self):
        for q in [pd.concat([self.query,self.query.iloc[[0]]]),self.query.drop(columns='pre_theme')]:
            with self.assertRaises(ValueError):infer_reference(fit_reference(self.train),q)

    def test_invalid_training_ratings_rejected(self):
        t=self.train.copy();t.loc[0,'rating_arousal']=np.nan
        with self.assertRaises(ValueError):fit_reference(t)

    def test_prediction_key_order_coverage_range(self):
        table=self.query[KEYS].copy();table['prediction']=5.
        for mode in ['order','missing','range','nan']:
            bad=table.copy()
            if mode=='order':bad=bad.iloc[::-1].reset_index(drop=True)
            if mode=='missing':bad=bad.iloc[:-1]
            if mode=='range':bad.loc[0,'prediction']=10
            if mode=='nan':bad.loc[0,'prediction']=np.nan
            with self.assertRaises(ValueError):audit_predictions(self.query,bad)

    def test_query_order_does_not_change_keyed_predictions(self):
        model=fit_reference(self.train);p=infer_reference(model,self.query)
        reversed_query=self.query.iloc[::-1];q=infer_reference(model,reversed_query)
        np.testing.assert_array_equal(p,q[::-1])


if __name__=='__main__':unittest.main(verbosity=2)
