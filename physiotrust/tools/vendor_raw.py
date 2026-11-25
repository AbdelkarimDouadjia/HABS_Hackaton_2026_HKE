"""Generate the eye-free raw-recording fork (physiotrust/raw/) from the published research/h100 extractor.

Same contract as vendor_method: the fork is produced from git blobs at SOURCE_REVISION by the exact, count-checked
edits below and nothing else, so its difference from the historical extractor is exactly this list. The historical
files are not touched. Every edit either removes eye-tracking code or routes record-map parsing and BDF access through
physiotrust/raw/guard.py (hand-written, not generated).

    python -m physiotrust.tools.vendor_raw            # write the generated files in physiotrust/raw/
    python -m physiotrust.tools.vendor_raw --check    # exit 1 if the checked-in fork differs (line endings folded)
"""
from __future__ import annotations

import argparse
import sys

from .vendor_method import REPO, SOURCE_DIR, SOURCE_REVISION, _blob, _checked_out

TARGET = REPO / "physiotrust" / "raw"
MODULES = ("definitions", "duration_physiology", "extract", "session_rest", "full_data", "cohort_filter")
COPIED = ("cohort_exclusion_proof.json",)
GUARD_IMPORT = "from .guard import ALLOWED_STREAMS, allowed_streams, eeg_block, open_reader\n"
HEADER = ("# Generated from {src}/{name}.py at {rev} by physiotrust/tools/vendor_raw.py (eye-free raw fork).\n"
          "# Do not edit by hand: change the generator and regenerate.\n")
MNE_BLOCK = ('        with mne.io.read_raw_bdf(recording.bdf, preload=False, include=names, verbose="ERROR") as raw:\n'
             '            if raw.info["sfreq"] != fs or raw.n_times < n:\n'
             '                raise ValueError("MNE and BDF master clock disagree")\n'
             '            if not np.allclose(raw.get_data(picks=names[:1], start=0, stop=100, units="uV")[0],\n'
             '                               reader.readSignal(eeg[0], 0, 100), atol=1e-7, rtol=1e-7):\n'
             '                raise ValueError("MNE and BDF numerical units disagree")\n')

# (module, start, end, expected count): delete from `start` (inclusive) up to `end` (exclusive; None = end of file).
CUTS = (
    ("definitions", "PUPIL_COLS=[", "RESP_COLS=[", 1),                 # pupil columns and the pupil clock helper
    ("definitions", "EYE_COLS=[", None, 1),                            # gaze columns (last definition in the file)
    ("duration_physiology", "def pupil(", "def respiration(", 1),      # pupil feature function
    ("duration_physiology", "def eye(", None, 1),                      # gaze feature function (last in the file)
    ("extract", "def gaze_channel_names(", "def extract(", 1),         # gaze stream mapping and reading
)
# (module, old, new, expected count)
EDITS = (
    ("extract", "import pyedflib\n", GUARD_IMPORT, 1),
    ("extract", '    "Pupil": d.PUPIL_COLS, "Gaze": d.EYE_COLS,\n', "", 1),
    ("extract", '    streams = {k.casefold(): v for group in maps["stream_map"].values() for k, v in group.items()}\n',
     '    streams = allowed_streams(maps["stream_map"])\n', 1),
    ("extract", "    with pyedflib.EdfReader(str(recording.bdf)) as reader:\n",
     "    with open_reader(recording.bdf, streams) as reader:\n", 1),
    ("extract", "        try:\n            gaze, state = gaze_signals(reader, streams, n, fs)\n"
                "        except (KeyError, ValueError, IndexError, OSError, RuntimeError):\n"
                '            gaze, state = None, "clock_or_sidecar_invalid"\n'
                '        counters[f"pupil_{state}_sessions"] += 1\n', "", 1),
    ("extract", "                if gaze is not None:\n                    t, p, eye = gaze\n"
                "                    a, b = np.searchsorted(t, [start, start + duration])\n"
                '                    add("Pupil", d.PUPIL_COLS, sig.pupil(t[a:b], p[:, a:b], start, duration))\n'
                "                    if eye is not None:\n                        coords, directions = eye\n"
                '                        add("Gaze", d.EYE_COLS, sig.eye(t[a:b], coords[:, a:b], p[:, a:b], '
                "directions[:, a:b], start, duration))\n", "", 1),
    # MNE reads whole BDF records (every channel) before selecting EEG; guarded per-channel reads replace it.
    ("extract", "import mne\n", "", 1),
    ("extract", MNE_BLOCK, "        with eeg_block(reader, eeg, names) as raw:  # guarded per-channel EEG reads\n", 1),
    ("session_rest", "import pyedflib\n", GUARD_IMPORT, 1),
    ("session_rest", "pyedflib.EdfReader(str(bdf), annotations_mode=0)",
     "open_reader(bdf, allowed_streams(groups), annotations_mode=0)", 2),
    ("session_rest", "    Strictly honors the zero-eye rule: gaze/pupil streams are explicitly dropped and never opened.\n",
     "    Eye-free fork: only the EEG, ECG, EDA and respiration streams are visible to this code.\n", 1),
    ("session_rest", '        by_name.pop("gaze", None)  # Explicitly never read gaze or pupil streams.\n',
     "        by_name = defaultdict(list, {k: v for k, v in by_name.items() if k in ALLOWED_STREAMS})\n", 1),
    ("full_data", "from .extract import gaze_channel_names, indices\n", "from .extract import indices\n" + GUARD_IMPORT, 1),
    ("full_data", "            available = {key.casefold(): desc for group in groups.values() for key, desc in group.items()}\n",
     "            available = allowed_streams(groups)\n", 1),
    ("full_data", '            gaze = gaze_channel_names(available["gaze"]) if "gaze" in available else {}\n'
                  '            streams_seen["Pupil"] += int({"pupildiameter_left", "pupildiameter_right"} <= gaze.keys())\n'
                  '            streams_seen["Gaze"] += int({"gaze_x", "gaze_y"} <= gaze.keys())\n', "", 1),
)


def _cut(text: str, name: str, start: str, end: str | None, count: int) -> str:
    found = text.count(start)
    if found != count:
        raise RuntimeError(f"{name}: expected {count} occurrence(s) of {start!r}, found {found}")
    a = text.index(start)
    if end is None:
        return text[:a].rstrip("\n") + "\n"
    if text.count(end) != 1 or text.index(end) < a:
        raise RuntimeError(f"{name}: end marker {end!r} must occur once after {start!r}")
    return text[:a] + text[text.index(end):]


def generate() -> dict[str, str]:
    files = {}
    for name in MODULES:
        text = _blob(f"{SOURCE_DIR}/{name}.py")
        for module, start, end, count in CUTS:
            if module == name:
                text = _cut(text, name, start, end, count)
        for module, old, new, count in EDITS:
            if module == name:
                found = text.count(old)
                if found != count:
                    raise RuntimeError(f"{name}: expected {count} occurrence(s) of {old!r}, found {found}")
                text = text.replace(old, new)
        files[f"{name}.py"] = HEADER.format(src=SOURCE_DIR, name=name, rev=SOURCE_REVISION[:12]) + text
    for name in COPIED:
        files[name] = _blob(f"{SOURCE_DIR}/{name}")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = generate()
    differ = [n for n, t in files.items() if not (TARGET / n).exists() or _checked_out(TARGET / n) != t.encode()]
    if args.check:
        print("raw fork matches generator" if not differ else f"raw fork differs: {differ}")
        return 1 if differ else 0
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (TARGET / name).write_bytes(text.encode("utf-8"))
    print(f"wrote {len(files)} files to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
