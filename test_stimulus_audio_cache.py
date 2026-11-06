from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import extract_stimulus_audio as run


class AcousticCacheChecks(unittest.TestCase):
    def test_keeps_silence_and_missing_rows_in_order_and_rejects_corrupt_resume(self):
        base = (run.ROOT / 'out/stimulus_audio_feasibility/cache_test_tmp').resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=base)
        folder = Path(temporary.name).resolve()
        self.assertEqual(folder.parent, base)
        try:
            output, feasibility = folder/'output', folder/'feasibility'
            output.mkdir();feasibility.mkdir()
            protocol = folder/'protocol.json';protocol.write_text('{}')
            rows = [{'video': name, 'path': 'videos/unit/'+name, 'sha256': digit*64, 'duration_s': '2'}
                for name,digit in [('silence.mp4','a'),('missing.mp4','b')]]
            wave = np.zeros(96000,dtype=np.float32)
            with threadpool_limits(limits=1):
                feature = run.audio.features(wave)
            np.savez_compressed(feasibility/'probe_waveforms48k.npz', video=np.array(['silence.mp4']),
                waveform=wave[None],mean=feature['mean'][None],sequence=feature['sequence'][None])
            (feasibility/'aligned_preflight.json').write_text(json.dumps({'real_clips':[{'video':'silence.mp4',
                'published_source_sha256':'a'*64,'decoded_asset_duration_s':2.}]}))
            @contextmanager
            def no_network(row,prefix):
                yield folder/'unused.mp4'
            frozen = {'unit_source':'fixed'}
            with patch.object(run,'OUT',output),patch.object(run,'PROTOCOL',protocol),patch.object(run,'FEASIBILITY',feasibility),\
                 patch.object(run,'load',return_value=({'source_hashes':frozen},rows)),patch.object(run,'hashes',return_value=frozen),\
                 patch.object(run.video,'transient_clip',side_effect=no_network),\
                 patch.object(run.audio,'inspect',return_value={'duration_s':2.,'has_audio':False}),threadpool_limits(limits=1):
                run.extract()
                with np.load(output/'features.npz',allow_pickle=False) as cached:
                    np.testing.assert_array_equal(cached['video'],['silence.mp4','missing.mp4'])
                    np.testing.assert_array_equal(cached['available'],[True,False])
                    self.assertTrue(np.isfinite(cached['mean'][0]).all())
                    self.assertTrue(np.isnan(cached['mean'][1]).all() and np.isnan(cached['sequence'][1]).all())
                with np.load(run.cache_path(1),allow_pickle=False) as missing:
                    self.assertEqual(missing['waveform'].size,0)
                stamp=run.cache_path(0).with_suffix('.json')
                damaged=json.loads(stamp.read_text());damaged['cache_sha256']='0'*64
                stamp.write_text(json.dumps(damaged))
                with self.assertRaises(AssertionError):
                    run.extract()
        finally:
            self.assertEqual(Path(temporary.name).resolve().parent,base)
            temporary.cleanup()


if __name__=='__main__':
    unittest.main()
