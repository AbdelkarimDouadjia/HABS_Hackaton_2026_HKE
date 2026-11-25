"""Eye-free raw pathway: generator, guard, parity with the historical extractor, and access spying on synthetic BDFs.

The historical extractor (research/h100) is imported here only as the comparator and as the positive control showing
that the spy detects eye-channel reads; the eye-free package itself never imports it (test_no_research_import).
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import mne
import numpy as np
import pyedflib

from physiotrust import synthetic_raw as S
from physiotrust.method import schema
from physiotrust.raw import extract as X
from physiotrust.raw import guard
from physiotrust.raw import session_rest as R
from physiotrust.tools import vendor_raw

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "physiotrust" / "raw"
EYE = re.compile(r"(?i)pupil|gaze|optical")


def _cfg():
    from physiotrust.cloud import config
    return config()


class Release:
    """Two synthetic releases with identical non-eye signals: one with eye channels, one without."""
    _dirs = {}

    @classmethod
    def get(cls, eye: bool):
        if eye not in cls._dirs:
            tmp = tempfile.mkdtemp(prefix="pt-raw-")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cls._dirs[eye] = S.write_release(Path(tmp) / "release", n_people=3, seed=11, eye=eye)
        return cls._dirs[eye]


def _spy():
    """Record the label of every channel read through pyedflib, and every channel list handed to MNE."""
    reads, mne_includes = [], []
    original_read, original_mne = pyedflib.EdfReader.readSignal, mne.io.read_raw_bdf

    def read(self, chn, *a, **k):
        reads.append(self.getLabel(chn))
        return original_read(self, chn, *a, **k)

    def raw_bdf(*a, include=None, **k):
        mne_includes.append(list(include or []))
        return original_mne(*a, include=include, **k)

    patches = [mock.patch.object(pyedflib.EdfReader, "readSignal", read), mock.patch.object(mne.io, "read_raw_bdf", raw_bdf)]
    return patches, reads, mne_includes


class GeneratedFork(unittest.TestCase):
    def test_fork_matches_generator(self):
        for name, text in vendor_raw.generate().items():
            self.assertEqual(vendor_raw._checked_out(RAW / name), text.encode(), name)

    def test_no_eye_logic_or_historical_import_in_fork(self):
        for path in RAW.glob("*.py"):
            if path.name == "guard.py":
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"(?i)pupil|gaze|opticalaxis|EYE_COLS", text), path.name)
            self.assertNotIn("research.h100", text.replace("research/h100", ""), path.name)

    def test_schema_matches_engine(self):
        self.assertEqual(list(X.MODALITIES), list(schema.MODALITIES))
        for m in X.MODALITIES:
            self.assertEqual(X.MODALITIES[m], schema.MODALITIES[m])
        self.assertEqual((X.FEATURES, X.QUALITY, X.RATINGS), (schema.FEATURES, schema.QUALITY, schema.RATINGS))

    def test_no_research_import(self):
        code = ("import sys, physiotrust.cloud, physiotrust.raw.extract, physiotrust.raw.session_rest; "
                "print(sorted(m for m in sys.modules if m == 'research' or m.startswith('research.')))")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[]")


class Guard(unittest.TestCase):
    def setUp(self):
        self.bdf = next((Release.get(True) / "PREPROCESSED").glob("*/*_task-emotion-video_multimodal.bdf"))
        maps = __import__("json").loads(self.bdf.with_suffix(".record_map").read_text())
        self.streams = guard.allowed_streams(maps["stream_map"])
        guard.reset_violations()

    def test_stream_map_reduced_to_four_streams(self):
        self.assertEqual(set(self.streams), {"eeg", "ecg", "gsr", "resp"})

    def test_eye_channel_refused_and_counted(self):
        with pyedflib.EdfReader(str(self.bdf)) as raw:  # edflib allows one open handle per file
            eye = [k for k, lab in enumerate(raw.getSignalLabels()) if EYE.search(lab)]
        self.assertTrue(eye)
        with guard.open_reader(self.bdf, self.streams) as r:
            for call in (r.readSignal, r.getPhysicalDimension, r.getSampleFrequency, r.getLabel):
                with self.assertRaises(guard.EyeAccessError):
                    call(eye[0])
            self.assertEqual(guard.violations(), 4)
            self.assertTrue(all(r.getSignalLabels()[k] == guard.WITHHELD for k in eye))
            self.assertTrue(all(r.getNSamples()[k] == 0 for k in eye))
            self.assertEqual(len(r.readSignal(0, 0, 10)), 10)  # an allowed channel still reads

    def test_eye_channel_declared_inside_an_allowed_stream_is_refused(self):
        with pyedflib.EdfReader(str(self.bdf)) as raw:
            eye = next(k for k, lab in enumerate(raw.getSignalLabels()) if EYE.search(lab))
        streams = dict(self.streams, eeg={"channel_indices": [0, eye]})
        with guard.open_reader(self.bdf, streams) as r, self.assertRaises(guard.EyeAccessError):
            r.readSignal(eye, 0, 10)

    def test_no_passthrough_to_raw_reader_methods(self):
        # Only the vetted API exists: any other pyedflib method (e.g. a digital-sample reader) is simply absent.
        with guard.open_reader(self.bdf, self.streams) as r:
            for name in ("read_digital_signal", "readsignal", "getSignalHeaders", "getHeader", "_reader_readSignal"):
                self.assertFalse(hasattr(r, name), name)
            public = {n for n in dir(r) if not n.startswith("_")}
            self.assertEqual(public, {"readSignal", "getPhysicalDimension", "getSampleFrequency", "getLabel",
                                      "getSignalLabels", "getNSamples", "getFileDuration", "readAnnotations", "close",
                                      "signals_in_file", "channels_read"})

    def test_foreign_stream_refused(self):
        with self.assertRaises(guard.EyeAccessError):
            guard.open_reader(self.bdf, dict(self.streams, gaze={"channel_ranges": [0, 1]}))

    def test_eeg_block_serves_only_the_full_montage(self):
        with guard.open_reader(self.bdf, self.streams) as r:
            eeg = guard.channel_indices(self.streams["eeg"])
            names = [r.getSignalLabels()[k] for k in eeg]
            block = guard.eeg_block(r, eeg, names)
            self.assertEqual(block.get_data(picks=names, start=0, stop=50, units="uV").shape, (len(eeg), 50))
            for bad in (dict(picks=names[:2]), dict(picks=names, units="V")):
                with self.assertRaises(ValueError):
                    block.get_data(**(dict(picks=names, start=0, stop=50, units="uV") | bad))

    def test_eeg_channel_list_checked(self):
        for names in ([], ["Fp1", ""], ["Fp1", "gaze_x"]):
            with self.assertRaises(guard.EyeAccessError):
                guard.eeg_channels(names)
        self.assertEqual(guard.eeg_channels(["Fp1", "Cz"]), ["Fp1", "Cz"])


class Extraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research.h100 import extract as H  # comparator only
        from research.h100 import session_rest as HR
        cls.H, cls.HR = H, HR
        cls.cfg = _cfg()

    def _fork(self, root):
        recs, counts, _ = X.inventory(root, prospective=True)
        rows = []
        for rec in recs:
            r, _, _ = X.extract(rec, self.cfg)
            amp = R.amplitude(rec, self.cfg["session_experiment"])[0]
            rest = R.multimodal(rec, self.cfg["session_experiment"])[0]
            rows += [dict(x, rest_amplitude=amp, **rest) for x in r]
        return X.frame_from(rows)

    def test_fork_equals_historical_on_non_eye_columns(self):
        root = Release.get(True)
        guard.reset_violations()
        fork = self._fork(root)
        self.assertEqual(guard.violations(), 0)
        recs, _, _ = self.H.inventory(root, prospective=True)
        rows = []
        for rec in recs:
            r, counts, _ = self.H.extract(rec, self.cfg)
            self.assertEqual(counts.get("pupil_mapped_sessions"), 1)  # the historical path did read the eye stream
            amp = self.HR.amplitude(rec, self.cfg["session_experiment"])[0]
            rest = self.HR.multimodal(rec, self.cfg["session_experiment"])[0]
            rows += [dict(x, rest_amplitude=amp, **rest) for x in r]
        hist = self.H.frame_from(rows)
        self.assertGreater(len(fork), 40)
        self.assertGreater(np.isfinite(fork[X.FEATURES].to_numpy(float)).mean(), .95)
        hist = hist[list(fork.columns)]
        eeg = [c for c in fork.columns if c.startswith(("clean_", "baseline_"))]
        rest = [c for c in fork.columns if c not in eeg]
        self.assertTrue(fork[rest].equals(hist[rest]))  # ECG, EDA, respiration, rest, keys, quality: exact
        a, b = fork[eeg].to_numpy(float), hist[eeg].to_numpy(float)
        self.assertTrue((np.isnan(a) == np.isnan(b)).all())
        # EEG: guarded per-channel reads instead of MNE; floating-point rounding only (measured max 2.8e-13)
        self.assertLess(float(np.nanmax(np.abs(a - b))), 1e-9)
        self.assertFalse([c for c in fork.columns if EYE.search(c)])

    def test_eye_channels_present_or_absent_give_identical_output(self):
        with_eye, without = self._fork(Release.get(True)), self._fork(Release.get(False))
        self.assertTrue(with_eye.equals(without))

    def test_spy_fork_reads_no_eye_channel_historical_does(self):
        root = Release.get(True)
        patches, reads, includes = _spy()
        for p in patches:
            p.start()
        try:
            self._fork(root)
            fork_reads, fork_includes = list(reads), list(includes)
            reads.clear()
            includes.clear()
            rec = self.H.inventory(root, prospective=True)[0][0]
            self.H.extract(rec, self.cfg)
            hist_reads = list(reads)
        finally:
            for p in patches:
                p.stop()
        self.assertTrue(fork_reads)
        self.assertFalse([lab for lab in fork_reads if EYE.search(lab)])
        self.assertEqual(fork_includes, [])  # the eye-free path never calls MNE (it decodes whole records)
        self.assertTrue([lab for lab in hist_reads if EYE.search(lab)])  # positive control: the spy sees eye reads


if __name__ == "__main__":
    unittest.main()
