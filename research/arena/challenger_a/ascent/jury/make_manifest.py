"""Write or check MANIFEST.sha256 for the jury evidence files.

Text files are hashed over LF-normalised bytes (CRLF -> LF); binary files (.png, .pdf) over raw bytes.

    python -B research/arena/challenger_a/ascent/jury/make_manifest.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
A = "research/arena/challenger_a/"
FILES = [
    "docs/Hackathon_Guidelines.pdf",
    "physiotrust/evidence.json",
    "physiotrust/FREEZE_E19.md",
    "physiotrust/FREEZE_E22.md",
    "physiotrust/FREEZE_E23C.md",
    "physiotrust/FREEZE_E24C.md",
    "physiotrust/e24c_ordinal.py",
    "physiotrust/verify/score_e24c.py",
    "EMPIRICAL_SUPREMACY_REPORT.md",
    "DISPATCH_AUTHORIZATION_AUDIT.md",
    A + "SCIENTIFIC_DECISION.md",
    A + "E22_DECISION.md",
    A + "E22_RESULTS.json",
    A + "e23c/PART_L_DECISION.md",
    A + "e23c/PART_M_DECISION.md",
    A + "e23c/E23C_PART_L_RESULTS.json",
    A + "e23c/E23C_PART_M_RESULTS.json",
    A + "e23c/SCORE_E23C.json",
    A + "e23c/E23C_figure.png",
    A + "e24c/PART_L_DECISION.md",
    A + "e24c/E24C_PART_L_RESULTS.json",
    A + "e24c/E24C_figure.png",
    A + "e24c/make_figure.py",
    A + "e24c/p0_audit/P0_DISPOSITION.md",
    A + "e24c/p0_audit/P0_WITNESSES.json",
    A + "e24c/p0_audit/verify_bundle_e24c.py",
    A + "e24c/mounted/PART_M_DECISION.md",
    A + "e24c/mounted/SCORE_E24C.json",
    A + "e24c/mounted/physiotrust_e24c_study.json",
    A + "e24c/mounted/PHYSIOTRUST_E24C_COVERAGE.json",
    A + "e24c/mounted/SHA256SUMS.txt",
    A + "e24c/mounted/TRUSTED_PROVENANCE_E24C.json",
    A + "e24c/mounted/RUN_RECORD_E24C.txt",
    A + "e25c/FREEZE_E25C.md",
    A + "e25c/e25c_rank.py",
    A + "e25c/test_e25c.py",
    A + "e25c/E25C_PART_L_RESULTS.json",
    A + "e25c/PART_L_DECISION_E25C.md",
    A + "e25c/RUN_PART_L_E25C.txt",
    A + "omega/LEDGER_OMEGA.md",
    A + "omega/OMEGA_figure.png",
    A + "omega/make_omega_figure.py",
    A + "ascent/jury/EVIDENCE_INDEX.md",
    A + "ascent/jury/DEMO/index.html",
    A + "ascent/jury/PAPER_OUTLINE.md",
    A + "ascent/jury/PRESENTATION_NARRATIVE.md",
    A + "ascent/jury/TECHNICAL_DEFENSE.md",
    A + "ascent/jury/REPRODUCE.md",
    A + "ascent/jury/SUBMISSION_REQUIREMENTS.md",
    A + "ascent/jury/make_manifest.py",
]
BINARY = {".png", ".pdf"}
HEADER = ("# sha256 manifest for the PhysioTrust jury evidence package\n"
          "# Text files: sha256 over LF-normalised bytes (CRLF -> LF). Binary (.png, .pdf): raw bytes.\n"
          "# Paths relative to the repository root. Regenerate: python -B "
          "research/arena/challenger_a/ascent/jury/make_manifest.py\n")


def digest(rel: str) -> str:
    b = (ROOT / rel).read_bytes()
    if Path(rel).suffix.lower() not in BINARY:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    lines = [f"{digest(f)}  {f}" for f in FILES]
    out = HERE / "MANIFEST.sha256"
    if "--check" in sys.argv:
        want = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0]
                for ln in out.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")}
        bad = [f for f in FILES if want.get(f) != digest(f)]
        print("OK" if not bad else "MISMATCH:\n" + "\n".join(bad))
        return 1 if bad else 0
    out.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(lines)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
