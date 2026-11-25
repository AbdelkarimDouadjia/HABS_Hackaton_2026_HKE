"""Generate the eye-free fork of the M18 method code (physiotrust/method/) from the published research/h100 sources.

The fork is produced mechanically from git blobs at SOURCE_REVISION by the exact, count-checked edits below and
nothing else, so its difference from the published method is exactly this list. A test regenerates it and requires
byte equality with the checked-in files.

    python -m physiotrust.tools.vendor_method            # write physiotrust/method/
    python -m physiotrust.tools.vendor_method --check    # exit 1 if the checked-in fork differs
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SOURCE_REVISION = "56bb131de33c37333dcd06d8b7e744f26ee4aa65"
SOURCE_DIR = "research/h100"
MODULES = ("calibration", "ratings", "median_baseline", "session_models", "robust_rest_eb", "cross_day_rest",
           "reliability_intervals")
REPO = Path(__file__).resolve().parents[2]
TARGET = REPO / "physiotrust" / "method"

# (module, old, new, expected count). Each edit removes an eye coordinate or an import of the raw-signal extractor.
EDITS = (
    ("calibration", "from .extract import QUALITY, RATINGS", "from .schema import QUALITY, RATINGS", 1),
    ("calibration", '    "Pupil": ["pupil_relative_change", "pupil_late_change"],\n', "", 1),
    ("calibration", ', "Pupil": TARGETS["Pupil"]}', "}", 1),
    ("ratings", "from .extract import FEATURES, MODALITIES, QUALITY, RATINGS",
     "from .schema import FEATURES, MODALITIES, QUALITY, RATINGS", 1),
    ("session_models", 'NON_EYE_OUTCOMES = [c for c in cal.OUTCOMES if c not in cal.TARGETS["Pupil"]]',
     "NON_EYE_OUTCOMES = list(cal.OUTCOMES)  # eye-free fork: every target is non-eye", 1),
    ("robust_rest_eb", "never opens or reads gaze/pupil streams", "never opens or reads eye-tracking streams", 1),
    ("reliability_intervals", ' if m != "Pupil"}', "}", 1),
)
HEADER = ("# Generated from {src}/{name}.py at {rev} by physiotrust/tools/vendor_method.py (eye-free fork).\n"
          "# Do not edit by hand: change the generator and regenerate.\n")


def _blob(path: str) -> str:
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{SOURCE_REVISION}:{path}"], check=True,
                         capture_output=True)
    return out.stdout.decode("utf-8").replace("\r\n", "\n")


def _checked_out(path: Path) -> bytes:
    """File bytes with CRLF folded to LF: Windows checkouts with core.autocrlf rewrite line endings."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def generate() -> dict[str, str]:
    files = {}
    for name in MODULES:
        text = _blob(f"{SOURCE_DIR}/{name}.py")
        for module, old, new, count in EDITS:
            if module == name:
                found = text.count(old)
                if found != count:
                    raise RuntimeError(f"{name}: expected {count} occurrence(s) of {old!r}, found {found}")
                text = text.replace(old, new)
        files[f"{name}.py"] = HEADER.format(src=SOURCE_DIR, name=name, rev=SOURCE_REVISION[:12]) + text
    protocol = json.loads(_blob(f"{SOURCE_DIR}/protocol.json"))
    protocol["modality_weights"].pop("Pupil")
    files["protocol.json"] = json.dumps(protocol, indent=2) + "\n"
    files["session_protocol.json"] = _blob(f"{SOURCE_DIR}/session_protocol.json")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = generate()
    differ = [n for n, t in files.items() if not (TARGET / n).exists() or _checked_out(TARGET / n) != t.encode()]
    if args.check:
        print("fork matches generator" if not differ else f"fork differs: {differ}")
        return 1 if differ else 0
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (TARGET / name).write_bytes(text.encode("utf-8"))
    print(f"wrote {len(files)} files to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
