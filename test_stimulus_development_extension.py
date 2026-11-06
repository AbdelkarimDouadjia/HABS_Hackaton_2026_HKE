import tempfile
import unittest
from pathlib import Path
import numpy as np
import extend_stimulus_affect_inputs as m


class DevelopmentExtensionChecks(unittest.TestCase):
    def test_legacy_values_preserved_and_duplicate_or_nonfinite_new_input_rejected(self):
        rng=np.random.default_rng(20261114)
        frames=rng.normal(size=(3,5,512));frames=(frames/np.linalg.norm(frames,axis=-1,keepdims=True)).astype(np.float32)
        axes=rng.normal(size=(9,512))*.01;times=np.tile([1.,3.,5.,7.,9.],(3,1))
        means,sequence=m.affect.project(frames[:2],axes)
        visual={'video':np.array(['a.mp4','b.mp4']),'frame_embeddings':frames[:2],'frame_times_s':times[:2]}
        affect={'video':visual['video'],'mean':means,'sequence':sequence,'axes':axes}
        result=m.combine(visual,affect,['c.mp4'],frames[2:],times[2:])
        for name in ['frame_embeddings','frame_times_s']:np.testing.assert_array_equal(result[name][:2],visual[name])
        for name in ['mean','sequence']:np.testing.assert_array_equal(result[name][:2],affect[name])
        expected=m.affect.project(frames[2:],axes)
        np.testing.assert_array_equal(result['mean'][2:],expected[0])
        np.testing.assert_array_equal(result['sequence'][2:],expected[1])
        with self.assertRaises(ValueError):m.combine(visual,affect,['A.mp4'],frames[2:],times[2:])
        with self.assertRaises(ValueError):m.combine(visual,affect,['c.mp4'],frames[2:]*np.nan,times[2:])

    def test_metadata_header_rejects_aggregate_index_before_loading_rows(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='extension_header_test_',dir=base) as folder:
            path=Path(folder).resolve();assert path.parent==base
            file=path/'metadata.csv'
            file.write_text('video,path,duration_s,width,height,fps,size_bytes,sha256,mean_arousal\n')
            with self.assertRaises(ValueError):m.visual.metadata(file)


if __name__=='__main__':
    unittest.main()
