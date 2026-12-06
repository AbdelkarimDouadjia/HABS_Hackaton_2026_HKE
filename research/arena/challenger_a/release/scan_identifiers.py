"""Fail-closed scan of STAGED changes (or given files) for organiser identifiers and credentials. Prints only the
location and the first 8 hex of the SHA-256 of a match, never the value. Local safeguard; history is not touched.

    python -B research/arena/challenger_a/release/scan_identifiers.py            # staged added lines
    python -B research/arena/challenger_a/release/scan_identifiers.py FILE ...   # whole files
Exit 1 on any match. Allowed placeholders: <TEAM_KEY>, <GUID>.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "uuid": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
    "github_token": re.compile(r"\b(ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "anthropic_key": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "sas_signature": re.compile(r"[?&]sig=[A-Za-z0-9%/+=]{10,}"),
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}
SELF = {"scan_identifiers.py", "test_scan_identifiers.py", "verify_release.py", "test_verify_release.py"}


def scan_lines(lines, where: str) -> list[str]:
    hits = []
    for n, line in lines:
        for kind, rx in PATTERNS.items():
            for m in rx.finditer(line):
                h = hashlib.sha256(m.group(0).encode()).hexdigest()[:8]
                hits.append(f"{where}:{n}: {kind} sha256[:8]={h}")
    return hits


def staged() -> list[str]:
    diff = subprocess.run(["git", "diff", "--cached", "-U0", "--no-color"], check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stdout
    hits, path, n = [], None, 0
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("@@"):
            n = int(re.search(r"\+(\d+)", ln).group(1)) - 1
        elif ln.startswith("+") and path and Path(path).name not in SELF:
            n += 1
            hits += scan_lines([(n, ln[1:])], path)
    return hits


def main(argv: list[str]) -> int:
    hits = []
    if argv:
        for f in argv:
            if Path(f).name not in SELF:
                hits += scan_lines(enumerate(Path(f).read_text(encoding="utf-8", errors="replace").splitlines(), 1), f)
    else:
        hits = staged()
    print("\n".join(hits) if hits else "no identifier or credential pattern")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
