import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from physiotrust import campaign_e31c as C
from physiotrust.verify import score_e31c as S
b = (root/"physiotrust/FREEZE_E31C.md").read_bytes().replace(b"\r\n", b"\n")
h = hashlib.sha256(b).hexdigest()
print("freeze_lf_sha256", h, "pinned", S.PINNED_PROTOCOL_LF_SHA256, "EQUAL", h == S.PINNED_PROTOCOL_LF_SHA256)
print("raw_bytes_have_crlf", b"\r\n" in (root/"physiotrust/FREEZE_E31C.md").read_bytes())
m = C.code_manifest()
import os; os.chdir(root)
g = S.manifest_at_revision("42ab32daa294ec9adcad0a9c78c72a6a540423a6")
print("code_manifest sha", m["sha256"]); print("git manifest sha ", g["sha256"])
print("files equal", m["files"] == g["files"], "n_files", len(m["files"]), len(g["files"]))
print("only_in_worktree", sorted(set(m["files"]) - set(g["files"])), "only_in_git", sorted(set(g["files"]) - set(m["files"])))
print("diff_hash", [k for k in m["files"] if k in g["files"] and m["files"][k] != g["files"][k]])
print("FREEZE_E31C in manifest", m["files"].get("FREEZE_E31C.md") == h, "e31c_ambiguity in manifest", "e31c_ambiguity.py" in m["files"])
print("verify/score_e31c in manifest", any("score_e31c" in k for k in m["files"]))
