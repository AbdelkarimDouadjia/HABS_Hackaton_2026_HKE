"""Release manifest for the jury-facing package: final/jury/** and release/**.

    python -B research/arena/challenger_a/release/make_release_manifest.py           # write
    python -B research/arena/challenger_a/release/make_release_manifest.py --check   # verify, exit 1 on mismatch

Text files are hashed over LF-normalised bytes (CRLF -> LF); binaries (.png, .pdf, .pptx) over raw bytes. Paths are
POSIX, relative to the repository root, sorted. The manifest does not list itself. Immutable provenance (organiser
receipts under e2*c/mounted/, scorer outputs, trusted-provenance records) is outside this manifest: those files are
pinned by their own SHA256SUMS.txt and by the scorers, and the claims registry points at them.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
JURY = HERE.parent / "final/jury"
OUT = HERE / "RELEASE_MANIFEST.sha256"
TEXT = {".md", ".py", ".json", ".html", ".svg", ".txt", ".css", ".csv"}
HEADER = ("# PhysioTrust release manifest (final/jury + release)\n"
          "# Text: sha256 over LF-normalised bytes; binary (.png/.pdf/.pptx): raw bytes. Paths relative to the repo root.\n"
          "# Regenerate: python -B research/arena/challenger_a/release/make_release_manifest.py\n")


def release_files() -> list[Path]:
    out = []
    for base in (JURY, HERE):
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p != OUT:
                out.append(p)
    return sorted(out, key=lambda p: p.relative_to(ROOT).as_posix())


def digest(p: Path) -> str:
    b = p.read_bytes()
    if p.suffix.lower() in TEXT:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def entries() -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in release_files()}


def render(e: dict[str, str]) -> str:
    return HEADER + "".join(f"{h}  {k}\n" for k, h in sorted(e.items()))


def parse(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            h, k = line.split("  ", 1)
            out[k] = h
    return out


def check() -> list[str]:
    if not OUT.is_file():
        return [f"{OUT.name} missing"]
    want, have = parse(OUT.read_text(encoding="utf-8")), entries()
    problems = [f"not in manifest: {k}" for k in sorted(set(have) - set(want))]
    problems += [f"listed but missing: {k}" for k in sorted(set(want) - set(have))]
    problems += [f"hash mismatch: {k}" for k in sorted(set(want) & set(have)) if want[k] != have[k]]
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        problems = check()
        for p in problems:
            print("FAIL", p)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    e = entries()
    OUT.write_text(render(e), encoding="utf-8", newline="\n")
    print(f"wrote {len(e)} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
