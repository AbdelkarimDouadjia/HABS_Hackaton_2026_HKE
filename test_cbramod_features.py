import unittest

import numpy as np

import cbramod_features as features


class FakeRaw:
    def __init__(self, signal, names, fs):
        self.signal, self.ch_names = signal, names
        self.info, self.n_times, self.calls = {'sfreq': fs}, signal.shape[1], []

    def get_data(self, picks, start, stop, units):
        assert units == 'uV'
        self.calls.append((start, stop))
        return self.signal[[self.ch_names.index(name) for name in picks], start:stop]


class CBraModFeaturesTest(unittest.TestCase):
    def test_temporal_moments_have_known_analytic_values_and_reverse_delta(self):
        tokens = np.broadcast_to(np.arange(10)[None, None, :, None], (2, 62, 10, 200))
        result = features.pool_features(tokens)
        np.testing.assert_allclose(result[:, :200], 4.5)
        np.testing.assert_allclose(result[:, 200:400], np.sqrt(8.25))
        np.testing.assert_allclose(result[:, 400:], 7.)
        reversed_result = features.pool_features(tokens[:, :, ::-1])
        np.testing.assert_array_equal(reversed_result[:, :400], result[:, :400])
        np.testing.assert_array_equal(reversed_result[:, 400:], -result[:, 400:])

    def test_window_reads_only_exact_measured_interval_and_ignores_outside_signal(self):
        fs = 250
        time = np.arange(20 * fs) / fs
        signal = np.tile(20 * np.sin(2 * np.pi * 10 * time), (62, 1))
        raw = FakeRaw(signal.copy(), features.CHANNELS, fs)
        x, quality = features.read_window(raw, 2.)
        self.assertEqual(raw.calls, [(500, 3000)])
        self.assertEqual(x.shape, (62, 2000))
        self.assertEqual(quality, 1.)
        changed = signal.copy()
        changed[:, :500] = 1e9
        changed[:, 3000:] = -1e9
        y, other_quality = features.read_window(FakeRaw(changed, features.CHANNELS, fs), 2.)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(quality, other_quality)
        peak = np.fft.rfftfreq(2000, 1 / 200)[np.argmax(abs(np.fft.rfft(x[0])))]
        self.assertAlmostEqual(peak, 10., places=7)

    def test_missing_channels_and_incomplete_windows_preserve_quality_failure(self):
        t = np.arange(5000) / 250
        signal = np.tile(20 * np.sin(2 * np.pi * 10 * t), (20, 1))
        x, quality = features.read_window(FakeRaw(signal, features.CHANNELS[:20], 250), 1.)
        self.assertEqual(quality, 0.)
        np.testing.assert_array_equal(x, np.zeros((62, 2000)))
        with self.assertRaises(ValueError):
            features.bounds(-.1, 250, 5000)
        with self.assertRaises(ValueError):
            features.bounds(11., 250, 5000)
        with self.assertRaises(ValueError):
            features.pool_features(np.zeros((1, 62, 9, 200)))
        with self.assertRaises(ValueError):
            features.pool_features(np.full((1, 62, 10, 200), np.nan))


if __name__ == '__main__':
    unittest.main()
