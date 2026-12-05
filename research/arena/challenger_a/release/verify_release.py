"""Fail-closed release verifier for the PhysioTrust jury package.

    python -B research/arena/challenger_a/release/verify_release.py [--json]

Exit 0 only if every check passes; any failure, or any check that cannot be carried out, exits 1.

Checks
  1. claims registry (release/CLAIMS.json): required fields, evidence classes, finite numbers, receipts exist, each
     receipt value matches by JSON path, revisions exist in git, untested claims have no receipt, and an untested
     campaign whose result file has appeared is reported as stale;
  2. jury-facing text (final/jury generated outputs and docs, including PPTX and PDF text): stale status phrases,
     placeholders, non-finite numbers, credential patterns and key-prefixed job IDs, CUDA/H100/GPU-use claims,
     ranking or deployment claims;
  3. broken relative links in Markdown and HTML;
  4. paper: 2-5 pages, at least two figures, every reference cited, DOIs/arXiv IDs well formed;
  5. historical ascent/jury files carry a superseded/status banner;
  6. release manifest (release/RELEASE_MANIFEST.sha256) matches the files on disk.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CA = "research/arena/challenger_a"
JURY = ROOT / CA / "final/jury"

EVIDENCE_CLASSES = {"measured", "classical-math", "synthetic", "validated", "untested", "organizer-fact"}
REQUIRED = ("id", "campaign", "evidence_class", "population", "endpoint", "comparator", "value", "uncertainty",
            "revisions", "receipt", "scorer", "horizon", "limits", "checks")
TEXT_SUFFIXES = {".md", ".html", ".txt", ".json", ".svg", ".py", ".css"}

STALE = [  # (name, regex); applied to jury-facing prose only (not to builder code, which holds both branches)
    ("E27C not executed", r"E27C[^.\n]{0,80}\b(not (been |yet )?executed|not (yet )?run|hypothesis|pending)\b"),
    ("not executed ... E27C", r"\b(not (been |yet )?executed|hypothesis|pending)\b[^.\n]{0,40}E27C"),
    ("E26C pending", r"E26C[^.\n]{0,40}\bpending\b"),
    ("no E27C result", r"\bno E27C (result|number|outcome)"),
]
PLACEHOLDER = r"\b(TODO|TBD|FIXME|XXX)\b|lorem ipsum"
NONFINITE = r"\bNaN\b|\bInfinity\b|(?<![A-Za-z])-?inf(?![A-Za-z])"
CREDENTIALS = [
    ("GitHub token", r"\bghp_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"),
    ("Hugging Face token", r"\bhf_[A-Za-z0-9]{20,}"),
    ("SAS signature", r"\bsv=\d{4}-\d{2}-\d{2}&[^\s\"']*sig=|[?&]sig=[A-Za-z0-9%+/=]{16,}"),
    ("storage account key", r"AccountKey=[A-Za-z0-9+/]{20,}"),
    ("key-prefixed job id", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}--20\d{2}"),
]
# Claims of GPU *use* (mentions such as "Did you use the GPU?" or "the H100 workflow" are not claims).
GPU_WORDS = (r"\b(ran|run|runs|executed|computed|trained|accelerated)\b[^.\n]{0,30}\b(on|with|using)\b[^.\n]{0,15}"
             r"\b(CUDA|GPUs?|H100)\b|\b(CUDA|GPU|H100)[- ](accelerated|powered|trained|speed-?up)\b|"
             r"\b(used|using|exploited) (the |an |a )?(CUDA|GPUs?|H100)\b(?!\?)")
GPU_OK = (r"\b(no|not|never|unused|without|although|cpu|unresolved|unverified|visible|is not proof|"
          r"rather than|instead|stop|caveat|claimed)\b")
OVERCLAIM = r"\b(first place|ranked first|deployment[- ]ready|production[- ]ready|clinically validated|state[- ]of[- ]the[- ]art)\b"
OVERCLAIM_OK = r"\b(no|not|never|without|do not|does not|is implied|nothing)\b"


class Report:
    def __init__(self):
        self.failures: list[str] = []
        self.passed: list[str] = []

    def fail(self, check: str, msg: str):
        self.failures.append(f"[{check}] {msg}")

    def ok(self, check: str, msg: str = ""):
        self.passed.append(f"[{check}] {msg}".rstrip())


# ------------------------------------------------------------------------------------------------ helpers
def _reject_constant(x):
    raise ValueError(f"non-finite JSON constant {x}")


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant)


def resolve(obj, path):
    """Follow a JSON path given as a list of keys, list indices, or {"field": value} list selectors."""
    cur = obj
    for seg in path:
        if isinstance(seg, dict):
            (k, v), = seg.items()
            matches = [x for x in cur if isinstance(x, dict) and x.get(k) == v]
            if len(matches) != 1:
                raise KeyError(f"selector {seg} matched {len(matches)} items")
            cur = matches[0]
        elif isinstance(seg, int):
            cur = cur[seg]
        else:
            if not isinstance(cur, dict) or seg not in cur:
                raise KeyError(seg)
            cur = cur[seg]
    return cur


def finite_numbers(obj, where="") -> list[str]:
    bad = []
    if isinstance(obj, float) and not math.isfinite(obj):
        bad.append(where)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += finite_numbers(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += finite_numbers(v, f"{where}[{i}]")
    return bad


def git_has(rev: str) -> bool:
    r = subprocess.run(["git", "cat-file", "-e", f"{rev}^{{commit}}"], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def pdf_text(p: Path) -> str:
    import pymupdf  # noqa: PLC0415  (missing module -> exception -> check fails closed)
    with pymupdf.open(p) as d:
        return "\n".join(page.get_text() for page in d)


def pdf_pages(p: Path) -> int:
    import pymupdf  # noqa: PLC0415
    with pymupdf.open(p) as d:
        return d.page_count


def pptx_text(p: Path) -> str:
    out = []
    with zipfile.ZipFile(p) as z:
        for n in sorted(z.namelist()):
            if re.match(r"ppt/(slides|notesSlides)/[^/]+\.xml$", n):
                xml = z.read(n).decode("utf-8")
                out.append(" ".join(re.findall(r"<a:t>([^<]*)</a:t>", xml)))
    return "\n".join(out)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_text(s: str) -> str:
    """Visible text via a real HTML parser (a regex strip would swallow text after a bare '<' such as 'k < r(p)')."""
    t = _Text()
    t.feed(s)
    t.close()
    return re.sub(r"\s+", " ", " ".join(t.out))


# ------------------------------------------------------------------------------------------------ text checks
def scan_text(name: str, text: str, rep: Report, *, prose: bool = True):
    """prose=False for builder code and data: credentials only (code legitimately holds both status branches)."""
    for label, pat in CREDENTIALS:
        for m in re.finditer(pat, text):
            rep.fail("credentials", f"{name}: {label} pattern at offset {m.start()}")
    if not prose:
        return
    for label, pat in STALE:
        for m in re.finditer(pat, text, re.I):
            rep.fail("stale-status", f"{name}: {label}: '{text[max(0, m.start() - 20):m.end() + 20].strip()}'")
    for m in re.finditer(PLACEHOLDER, text):
        rep.fail("placeholder", f"{name}: '{text[max(0, m.start() - 20):m.end() + 20].strip()}'")
    if re.search(r"lorem ipsum", text, re.I):
        rep.fail("placeholder", f"{name}: lorem ipsum")
    for m in re.finditer(NONFINITE, text):
        rep.fail("nonfinite", f"{name}: '{text[max(0, m.start() - 20):m.end() + 20].strip()}'")
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        if re.search(GPU_WORDS, sent) and not re.search(GPU_OK, sent, re.I):
            rep.fail("gpu-claim", f"{name}: '{sent.strip()[:160]}'")
        if re.search(OVERCLAIM, sent, re.I) and not re.search(OVERCLAIM_OK, sent, re.I):
            rep.fail("overclaim", f"{name}: '{sent.strip()[:160]}'")


def jury_files() -> list[Path]:
    files = []
    for p in sorted(JURY.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            files.append(p)
    files += sorted(p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return files


def check_text(rep: Report):
    n = 0
    for p in jury_files():
        rel = p.relative_to(ROOT).as_posix()
        if p.parent == HERE and p.name in {"verify_release.py", "test_verify_release.py"}:
            continue  # the verifier and its tests contain the patterns they look for
        try:
            if p.suffix in {".py", ".json"}:
                scan_text(rel, p.read_text(encoding="utf-8-sig"), rep, prose=False)
            elif p.suffix == ".html":
                raw = p.read_text(encoding="utf-8")
                scan_text(rel, raw, rep, prose=False)
                scan_text(rel, html_text(raw) + " " + " ".join(re.findall(r'"value":"([^"]*)"', raw)), rep)
            elif p.suffix in {".md", ".txt", ".svg", ".sha256"}:
                scan_text(rel, p.read_text(encoding="utf-8-sig"), rep, prose=p.suffix in {".md", ".txt"})
            elif p.suffix == ".pptx":
                scan_text(rel, pptx_text(p), rep)
            elif p.suffix == ".pdf":
                scan_text(rel, pdf_text(p), rep)
            else:
                continue
            n += 1
        except Exception as e:  # noqa: BLE001  (fail closed)
            rep.fail("text", f"{rel}: could not be scanned ({type(e).__name__}: {e})")
    rep.ok("text", f"{n} files scanned")


def check_links(rep: Report):
    n = 0
    targets = [p for p in jury_files() if p.suffix in {".md", ".html"}]
    targets += sorted((ROOT / CA / "ascent/jury").rglob("*.md")) + [ROOT / CA / "ascent/jury/DEMO/index.html"]
    for p in targets:
        s = p.read_text(encoding="utf-8-sig")
        links = re.findall(r"\]\(([^)\s]+)\)", s) if p.suffix == ".md" else re.findall(r'(?:href|src)="([^"]+)"', s)
        for link in links:
            if re.match(r"^(https?:|mailto:|#|data:)", link) or "${" in link or "{" in link:
                continue
            if link.startswith("file:"):
                rep.fail("links", f"{p.relative_to(ROOT).as_posix()}: absolute file: URL is not portable: {link[:90]}")
                continue
            target = (p.parent / link.split("#")[0]).resolve()
            n += 1
            if not target.exists():
                rep.fail("links", f"{p.relative_to(ROOT).as_posix()}: broken link {link}")
    rep.ok("links", f"{n} relative links checked")


# ------------------------------------------------------------------------------------------------ claims
def check_claims(rep: Report, claims_path: Path = HERE / "CLAIMS.json"):
    try:
        reg = load_json(claims_path)
    except Exception as e:  # noqa: BLE001
        rep.fail("claims", f"cannot load {claims_path.name}: {e}")
        return
    ids = set()
    for c in reg.get("claims", []):
        cid = c.get("id", "?")
        missing = [k for k in REQUIRED if k not in c]
        if missing:
            rep.fail("claims", f"{cid}: missing fields {missing}")
            continue
        if cid in ids:
            rep.fail("claims", f"duplicate claim id {cid}")
        ids.add(cid)
        if c["evidence_class"] not in EVIDENCE_CLASSES:
            rep.fail("claims", f"{cid}: unknown evidence_class {c['evidence_class']}")
        bad = finite_numbers(c, cid)
        if bad:
            rep.fail("claims", f"{cid}: non-finite numbers at {bad}")
        if c["evidence_class"] == "untested":
            if c["receipt"] is not None or c["value"] is not None or c["checks"]:
                rep.fail("claims", f"{cid}: untested claims must have no receipt, value or checks")
            opt = (reg.get("optional_result_files") or {}).get(c["campaign"])
            if opt and (ROOT / opt).exists():
                rep.fail("claims", f"{cid}: marked untested but {opt} exists; update the claim")
            continue
        if not c["receipt"]:
            rep.fail("claims", f"{cid}: non-untested claim without receipt")
            continue
        rp = ROOT / c["receipt"]
        if not rp.is_file():
            rep.fail("claims", f"{cid}: receipt missing: {c['receipt']}")
            continue
        if not c["checks"]:
            rep.fail("claims", f"{cid}: no receipt checks")
        for rev in c["revisions"]:
            if not git_has(rev):
                rep.fail("claims", f"{cid}: revision {rev} not found in git")
        data = None
        for chk in c["checks"]:
            try:
                t = chk["type"]
                if t == "text_contains":
                    if chk["text"] not in rp.read_text(encoding="utf-8-sig"):
                        rep.fail("claims", f"{cid}: '{chk['text']}' not in {c['receipt']}")
                    continue
                if t == "pdf_text_contains":
                    if chk["text"] not in re.sub(r"\s+", " ", pdf_text(rp)):
                        rep.fail("claims", f"{cid}: '{chk['text']}' not in {c['receipt']}")
                    continue
                data = data if data is not None else load_json(rp)
                got = resolve(data, chk["path"])
                if t == "number":
                    if not isinstance(got, (int, float)) or isinstance(got, bool) or not math.isfinite(got) \
                            or abs(got - chk["expected"]) > chk.get("tol", 1e-12):
                        rep.fail("claims", f"{cid}: {chk['path']} = {got!r}, expected {chk['expected']!r}")
                elif t == "equals":
                    if got != chk["expected"]:
                        rep.fail("claims", f"{cid}: {chk['path']} = {got!r}, expected {chk['expected']!r}")
                else:
                    rep.fail("claims", f"{cid}: unknown check type {t}")
            except Exception as e:  # noqa: BLE001  (fail closed)
                rep.fail("claims", f"{cid}: check {chk} failed: {type(e).__name__}: {e}")
        # the registry's own stated value must agree with the receipt checks where it is a scalar number
        nums = [k for k in c["checks"] if k.get("type") == "number"]
        if isinstance(c["value"], (int, float)) and not isinstance(c["value"], bool) and nums:
            if all(abs(c["value"] - k["expected"]) > 1e-12 for k in nums):
                rep.fail("claims", f"{cid}: stated value {c['value']} matches none of its receipt checks")
    rep.ok("claims", f"{len(ids)} claims")


# ------------------------------------------------------------------------------------------------ paper
def check_paper(rep: Report):
    pdf = JURY / "paper/PhysioTrust_paper_draft.pdf"
    htm = JURY / "paper/PhysioTrust_paper_draft.html"
    try:
        n = pdf_pages(pdf)
        if not 2 <= n <= 5:
            rep.fail("paper", f"{n} pages (guide: 2-5)")
        s = htm.read_text(encoding="utf-8")
        figs = s.count("<figure")
        if figs < 2:
            rep.fail("paper", f"{figs} figures (guide: at least 2)")
        body, _, refs = s.partition("<h2>References</h2>")
        ref_ids = re.findall(r"<p>\[(\d+)\]", refs)
        cited = set()
        for grp in re.findall(r"\[(\d+(?:\s*[–,-]\s*\d+)*(?:\s*,\s*\d+)*)\]", html_text(body)):
            for part in re.split(r"\s*,\s*", grp):
                if re.search(r"[–-]", part):
                    a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
                    cited.update(str(i) for i in range(a, b + 1))
                else:
                    cited.add(part.strip())
        for r in ref_ids:
            if r not in cited:
                rep.fail("paper", f"reference [{r}] is never cited")
        for d in re.findall(r"doi:(\S+?)(?=</p>|\s|$)", refs):
            if not re.fullmatch(r"10\.\d{4,9}/[^\s<]+", d):
                rep.fail("paper", f"malformed DOI {d}")
        for a in re.findall(r"arXiv:([^\s<]+)", refs):
            a = a.rstrip(".,;")
            if not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", a):
                rep.fail("paper", f"malformed arXiv id {a}")
        rep.ok("paper", f"{n} pages, {figs} figures, {len(ref_ids)} references")
    except Exception as e:  # noqa: BLE001
        rep.fail("paper", f"cannot check paper: {type(e).__name__}: {e}")


def check_superseded(rep: Report):
    asc = ROOT / CA / "ascent/jury"
    demo = asc / "DEMO/index.html"
    if "SUPERSEDED" not in demo.read_text(encoding="utf-8"):
        rep.fail("superseded", "ascent/jury/DEMO/index.html lacks a SUPERSEDED banner")
    for p in sorted(asc.glob("*.md")):
        if "Status note (5 Dec 2026, release)" not in p.read_text(encoding="utf-8-sig"):
            rep.fail("superseded", f"{p.relative_to(ROOT).as_posix()} lacks the release status note")
    rep.ok("superseded")


def check_manifest(rep: Report):
    sys.path.insert(0, str(HERE))
    try:
        import make_release_manifest as mm  # noqa: PLC0415
        problems = mm.check()
        for pr in problems:
            rep.fail("manifest", pr)
        rep.ok("manifest", f"{len(mm.release_files())} files")
    except Exception as e:  # noqa: BLE001
        rep.fail("manifest", f"cannot check manifest: {type(e).__name__}: {e}")


def run() -> Report:
    rep = Report()
    check_claims(rep)
    check_text(rep)
    check_links(rep)
    check_paper(rep)
    check_superseded(rep)
    check_manifest(rep)
    return rep


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rep = run()
    if "--json" in argv:
        print(json.dumps({"passed": rep.passed, "failures": rep.failures}, indent=1))
    else:
        for line in rep.passed:
            print("PASS", line)
        for line in rep.failures:
            print("FAIL", line)
        print(f"\n{'RELEASE OK' if not rep.failures else 'RELEASE FAILED'}: {len(rep.failures)} failure(s)")
    return 0 if not rep.failures else 1


if __name__ == "__main__":
    sys.exit(main())
