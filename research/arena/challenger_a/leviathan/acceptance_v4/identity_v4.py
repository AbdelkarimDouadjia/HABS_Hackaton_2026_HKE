"""Acceptance v4, C1/C2 identity: manifest, protocol pin and scorer hash (read-only)."""
import hashlib
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
os.chdir(root)
sys.path.insert(0, str(root))
from physiotrust import campaign_e31c as C31  # noqa: E402
from physiotrust.verify import score_e31c as S31  # noqa: E402

FROZEN_REV = "42ab32daa294ec9adcad0a9c78c72a6a540423a6"
REV = "42708e07939638986c17cd751684505ac80ea693"
live = C31.code_manifest()
m_frozen = S31.manifest_at_revision(FROZEN_REV)
m_rev = S31.manifest_at_revision(REV)
print("code_manifest(worktree)      ", live["sha256"], len(live["files"]))
print("manifest_at_revision(42ab32d)", m_frozen["sha256"], len(m_frozen["files"]))
print("manifest_at_revision(42708e0)", m_rev["sha256"], len(m_rev["files"]))
print("files identical (live vs 42ab32d):", live["files"] == m_frozen["files"])
print("any verify/ or tests/ entry in manifest:", [k for k in live["files"] if k.startswith(("verify/", "tests/"))])
proto = (root / "physiotrust" / "FREEZE_E31C.md").read_bytes()
print("FREEZE_E31C LF sha256        ", hashlib.sha256(proto.replace(b"\r\n", b"\n")).hexdigest(),
      "raw", hashlib.sha256(proto).hexdigest() == hashlib.sha256(proto.replace(b"\r\n", b"\n")).hexdigest())
print("PINNED_PROTOCOL_LF_SHA256    ", S31.PINNED_PROTOCOL_LF_SHA256)
print("manifest FREEZE_E31C entry   ", live["files"]["FREEZE_E31C.md"])
print("SCORER_REVISION              ", S31.SCORER_REVISION)
print("scorer_file_lf_sha256()      ", S31.scorer_file_lf_sha256())
raw = (root / "physiotrust" / "verify" / "score_e31c.py").read_bytes()
print("scorer raw has CRLF:", b"\r\n" in raw)
ok = (live["sha256"] == m_frozen["sha256"] == m_rev["sha256"]
      == "38f0a3a135f03ba10a03532fb04db9007973d29f8aa924218b704d58de51e2de"
      and S31.PINNED_PROTOCOL_LF_SHA256 == live["files"]["FREEZE_E31C.md"]
      and S31.scorer_file_lf_sha256() == "1952b84240da88debc97c84485a9e9a68605cd3fb7e8fdd6b8e13142e9bbc026")
print("IDENTITY_OK", ok)
