import unittest
import numpy as np
import torch

import panns_frontend as f
import panns_audio_features as m


class PannsInputChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_conv_stft_matches_independent_numpy_fft_with_reflect_padding(self):
        x = np.random.default_rng(4).normal(size=32000).astype('float32')
        net = f.STFT()
        with torch.inference_mode():
            real, imag = net(torch.from_numpy(x[None]))
        window = .5 - .5 * np.cos(2 * np.pi * np.arange(1024) / 1024)
        framed = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512, mode='reflect'), 1024)[::320]
        reference = np.fft.rfft(framed * window, axis=1)
        np.testing.assert_allclose(real.numpy()[0, 0], reference.real, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(imag.numpy()[0, 0], reference.imag, rtol=1e-5, atol=1e-4)

    def test_published_db_floor_and_level_response_without_normalization(self):
        mel = f.LogmelFilterBank(sr=32000, n_fft=1024, n_mels=64, fmin=50,
            fmax=14000, ref=1., amin=1e-10, top_db=None, freeze_parameters=True)
        with torch.no_grad():
            mel.melW.copy_(torch.from_numpy(np.random.default_rng(1).uniform(.001, .01, (513, 64)).astype('float32')))
        power = torch.ones(1, 1, 10, 513)
        with torch.inference_mode():
            loud, quiet = mel(power), mel(power * .01)
            silence = mel(torch.zeros_like(power))
        torch.testing.assert_close(loud - quiet, torch.full_like(loud, 20.), rtol=0, atol=3e-6)
        torch.testing.assert_close(silence, torch.full_like(silence, -100.), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            f.SpecAugmentation()(power)

    def test_resampling_preserves_latency_length_silence_and_level(self):
        impulse = np.zeros(48000, dtype='float32'); impulse[36000] = .5
        sampled = m.resample(impulse)
        self.assertEqual(len(sampled), 32000)
        self.assertLessEqual(abs(int(np.argmax(abs(sampled))) - 24000), 1)
        np.testing.assert_allclose(m.resample(impulse * .2), m.resample(impulse) * .2, rtol=2e-7, atol=0)
        np.testing.assert_array_equal(m.resample(np.zeros(48001)), np.zeros(32001, dtype='float32'))
        with self.assertRaises(ValueError):
            m.resample(np.full(48000, np.nan))


if __name__ == '__main__':
    unittest.main()
