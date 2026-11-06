from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import stimulus_audio_features as m


class StimulusAudioChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_finite_silence_invalid_inputs_and_feature_shapes(self):
        result = m.features(np.zeros(2 * m.SAMPLE_RATE))
        self.assertEqual(result['mean'].shape, (136,))
        self.assertEqual(result['sequence'].shape, (680,))
        self.assertEqual(len(m.NAMES), 136)
        self.assertAlmostEqual(result['mean'][128], -120.)
        for bad in [np.zeros(100), np.array([np.nan] * m.SAMPLE_RATE), np.zeros((m.SAMPLE_RATE, 2))]:
            with self.assertRaises(ValueError):
                m.features(bad)

    def test_tone_frequency_level_and_temporal_response(self):
        time = np.arange(2 * m.SAMPLE_RATE) / m.SAMPLE_RATE
        low = .1 * np.sin(2 * np.pi * 440 * time)
        a, louder = m.features(low), m.features(2 * low)
        np.testing.assert_allclose(louder['mean'][128] - a['mean'][128], 20*np.log10(2), rtol=0, atol=1e-10)
        high = m.features(.1 * np.sin(2*np.pi*4000*time))
        self.assertGreater(high['mean'][130], a['mean'][130] + 3000)
        step = low.copy();step[:m.SAMPLE_RATE] = 0.
        blocks = m.features(step)['sequence'].reshape(5, 136)
        self.assertLess(blocks[0,128], -119.)
        self.assertGreater(blocks[-1,128], -30.)
        np.testing.assert_array_equal(m.features(step)['sequence'], blocks.ravel())

    def test_decoder_preserves_delayed_stream_timing_and_is_repeatable(self):
        base = (m.visual.ROOT / 'out/stimulus_audio_feasibility/test_tmp').resolve()
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=base)
        folder = Path(temporary.name).resolve()
        self.assertEqual(folder.parent, base)
        try:
            target = folder / 'delayed.mkv'
            command = [str(m.decoder()), '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-f', 'lavfi', '-i', 'color=c=black:s=32x32:r=25:d=2', '-itsoffset', '0.75',
                '-f', 'lavfi', '-i', 'sine=frequency=1000:sample_rate=48000:duration=1.25',
                '-c:v', 'ffv1', '-c:a', 'pcm_s16le', str(target)]
            subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
            info = m.inspect(target)
            self.assertTrue(info['has_audio']);self.assertEqual(info['duration_s'], 2.)
            a, b = m.decode(target, 2.), m.decode(target, 2.)
            self.assertEqual(a.shape, (96000,));np.testing.assert_array_equal(a, b)
            self.assertLess(float(np.max(abs(a[:int(.70*m.SAMPLE_RATE)]))), 1e-7)
            self.assertGreater(float(np.sqrt(np.mean(a[m.SAMPLE_RATE:]**2))), .05)
        finally:
            self.assertEqual(Path(temporary.name).resolve().parent, base)
            temporary.cleanup()


if __name__ == '__main__':
    unittest.main()
