"""Write two separate manifests and never combine them (PROJECT OMEGA DOMINION section 2).

A  the competition-eligible candidate: origin/main as of the last commit whose committer date precedes the reported
   deadline (30 Nov 2026 22:00 Europe/Paris). Bound by git blob SHA-1 per path (exact content, no copy needed).
   Push time and the organisers' snapshot rule are NOT verified: organiser confirmation is required.
B  the post-deadline research extension: every file covered by RELEASE_MANIFEST.sha256 on this branch (sha256).
Usage (repository root): python -B research/arena/challenger_a/release/make_eligibility_manifests.py [--check]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A_COMMIT = "ac3a79a93e8011615d91ac7ad456c5e736934a25"
A_TREE = "ede28b26843dd260e6945915ff720230d51b6768"
A_OUT, B_SRC = HERE / "MANIFEST_A_HANDIN_CANDIDATE.txt", HERE / "RELEASE_MANIFEST.sha256"


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout


def manifest_a() -> str:
    if _git("rev-parse", f"{A_COMMIT}^{{tree}}").strip() != A_TREE:
        raise SystemExit("hand-in candidate tree mismatch")
    head = (f"# A. Competition-eligible CANDIDATE: main {A_COMMIT} (tree {A_TREE}), committer date "
            "2026-11-30T17:36:23+01:00, the last main commit before the 30 Nov 22:00 Paris deadline.\n"
            "# Next main commit: 37de2fc, 2026-12-02. Push time and the organisers' snapshot rule are unverified.\n"
            "# Format: <mode> <type> <git blob sha1>\t<path>. Never merged with manifest B.\n")
    return head + _git("ls-tree", "-r", A_COMMIT)


def main(argv: list[str]) -> int:
    text = manifest_a()
    if "--check" in argv:
        ok = A_OUT.read_text(encoding="utf-8") == text and B_SRC.is_file()
        print("MANIFEST A", "OK" if ok else "DIFFERS")
        return 0 if ok else 1
    A_OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"A: {text.count(chr(10)) - 3} entries -> {A_OUT.name}; B: {B_SRC.name} (separate)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
