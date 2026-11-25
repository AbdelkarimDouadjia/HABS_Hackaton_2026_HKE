"""Fail-closed access boundary for raw recordings: only EEG, ECG, EDA (GSR) and respiration channels are readable.

Every BDF reader the eye-free extractor opens goes through `open_reader`, and every record map is filtered by
`allowed_streams` as soon as it is parsed, so the eye-tracking stream's description is dropped without being
interpreted. The reader refuses any per-channel call (signal, unit, rate, label) on a channel outside the four allowed
streams, or on one whose label names an eye signal, by raising `EyeAccessError`. Header metadata that the BDF format
returns for all channels at once (the label list, the sample-count array) comes back with every other entry withheld.

Each refusal is also counted in `violations()`, per process, because the vendored extractor catches broad exception
classes in places; the cloud study reads this counter after each recording and its scorer requires a total of zero.

EEG windows are read through `eeg_block`, channel by channel, with the same guarded reader. MNE is not used in this
package, because its BDF reader converts every channel of each data record (eye channels included) to integers before
selecting the requested ones.

Stated limits:
- The BDF header (labels, units, rates and sample counts of every channel) is parsed when a file is opened, because the
  format requires it; this guard also reads labels to recognize eye-labelled channels. No eye-channel sample is
  requested, decoded or returned through any API call in this package.
- Below the API, pyedflib's C library and the operating system read the file in buffered blocks, which can contain
  bytes of neighbouring channels. Those bytes are not interpreted by this code.
"""
from __future__ import annotations

import re

import numpy as np
import pyedflib

ALLOWED_STREAMS = ("eeg", "ecg", "gsr", "resp")
EYE_LABEL = re.compile(r"(?i)pupil|gaze|eye|optical|fixation|saccade|blink")
WITHHELD = ""
_VIOLATIONS = [0]


class EyeAccessError(RuntimeError):
    """Raised on any attempt to read a channel outside the EEG/ECG/EDA/respiration streams."""


def violations() -> int:
    return _VIOLATIONS[0]


def reset_violations() -> None:
    _VIOLATIONS[0] = 0


def _refuse(message: str):
    _VIOLATIONS[0] += 1
    raise EyeAccessError(message)


def channel_indices(info) -> list[int]:
    """Channel indices of one stream description (the record-map format used by the release)."""
    if "channel_indices" in info:
        return [int(k) for k in info["channel_indices"]]
    first, last = info["channel_ranges"]
    return list(range(int(first), int(last) + 1))


def allowed_streams(stream_map: dict) -> dict:
    """The record map reduced to the four allowed streams (case-folded names, later duplicates win, as upstream)."""
    return {name.casefold(): desc for group in stream_map.values() for name, desc in group.items()
            if name.casefold() in ALLOWED_STREAMS}


def eeg_channels(names) -> list[str]:
    """EEG channel names handed to MNE: refuses withheld or eye-like names."""
    names = list(names)
    if not names or any(n == WITHHELD or EYE_LABEL.search(str(n)) for n in names):
        _refuse("EEG channel list contains a withheld or eye-like channel")
    return names


class _EEGBlock:
    """Stand-in for the MNE raw object the historical extractor used: EEG windows in microvolts, guarded reads."""

    def __init__(self, reader, indices, names):
        self._reader, self._indices, self._names = reader, [int(k) for k in indices], eeg_channels(names)
        if len(self._indices) != len(self._names):
            _refuse("EEG channel list and indices disagree")

    def get_data(self, picks, start, stop, units="uV"):
        if units != "uV" or list(picks) != self._names:
            raise ValueError("the eye-free EEG block serves the full EEG montage in microvolts only")
        return np.stack([self._reader.readSignal(k, int(start), int(stop) - int(start)) for k in self._indices])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def eeg_block(reader, indices, names) -> _EEGBlock:
    """EEG windows read channel by channel through the guard (EEG units are verified as microvolts upstream)."""
    return _EEGBlock(reader, indices, names)


class GuardedReader:
    """The subset of pyedflib.EdfReader used by the extractor, restricted to the allowed channels."""

    def __init__(self, path, streams: dict, **kwargs):
        if set(streams) - set(ALLOWED_STREAMS):
            _refuse("stream map contains a stream outside EEG/ECG/EDA/respiration")
        self._reader = pyedflib.EdfReader(str(path), **kwargs)
        labels = self._reader.getSignalLabels()
        declared = {k for desc in streams.values() for k in channel_indices(desc)}
        self._allowed = frozenset(k for k in declared if 0 <= k < len(labels) and not EYE_LABEL.search(labels[k]))
        self._labels = [lab if k in self._allowed else WITHHELD for k, lab in enumerate(labels)]
        self.signals_in_file = self._reader.signals_in_file
        self.channels_read: set[int] = set()

    def _check(self, k) -> int:
        k = int(k)
        if k not in self._allowed:
            _refuse(f"channel {k} is outside the EEG/ECG/EDA/respiration streams")
        return k

    def readSignal(self, k, *args, **kwargs):  # noqa: N802 (pyedflib API)
        k = self._check(k)
        self.channels_read.add(k)
        return self._reader.readSignal(k, *args, **kwargs)

    def getPhysicalDimension(self, k):  # noqa: N802
        return self._reader.getPhysicalDimension(self._check(k))

    def getSampleFrequency(self, k):  # noqa: N802
        return self._reader.getSampleFrequency(self._check(k))

    def getLabel(self, k):  # noqa: N802
        return self._reader.getLabel(self._check(k))

    def getSignalLabels(self):  # noqa: N802
        return list(self._labels)

    def getNSamples(self):  # noqa: N802
        counts = np.asarray(self._reader.getNSamples()).copy()
        mask = np.ones(len(counts), dtype=bool)
        mask[list(self._allowed)] = False
        counts[mask] = 0
        return counts

    def getFileDuration(self):  # noqa: N802
        return self._reader.getFileDuration()

    def readAnnotations(self):  # noqa: N802
        return self._reader.readAnnotations()

    def close(self):
        self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def open_reader(path, streams: dict, **kwargs) -> GuardedReader:
    return GuardedReader(path, streams, **kwargs)
