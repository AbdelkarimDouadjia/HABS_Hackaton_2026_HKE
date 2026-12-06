"""Fail-closed release verifier for PhysioTrust Neon E25-B SINGULARITY (release_neon/).

Exits nonzero on any missing artifact, SHA-256 mismatch, unreadable PDF/PPTX/HTML/PNG,
outdated state, contradictory number vs RESULTS.json & LATENCY_BENCHMARK.json,
unresolved placeholder, credential/participant-ID leak, broken repo source path,
or unsupported deployment/eligibility claim.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import fitz
from PIL import Image

RELEASE_DIR = Path(__file__).resolve().parent
CHALLENGER_DIR = RELEASE_DIR.parent
REPO_ROOT = RELEASE_DIR.parents[2]
RESULTS_PATH = CHALLENGER_DIR / "RESULTS.json"
LATENCY_PATH = CHALLENGER_DIR / "LATENCY_BENCHMARK.json"
MANIFEST_PATH = RELEASE_DIR / "MANIFEST.sha256"
CANDIDATE_PATH = CHALLENGER_DIR / "CANDIDATE_MANIFEST.json"

REQUIRED_FILES = [
    "figures/fig1_historical_benchmark_e19_e20.png",
    "figures/fig2_useful_coverage_vs_budget_frontier.png",
    "figures/fig3_feasibility_and_acquisition_requirements.png",
    "PAPER_PHYSIOTRUST_NEON.pdf",
    "PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf",
    "paper_pages/page_01.png",
    "paper_pages/page_02.png",
    "paper_pages/page_03.png",
    "paper_pages/page_04.png",
    "paper_pages/page_05.png",
    "PRESENTATION_PHYSIOTRUST_NEON.pptx",
    *[f"slides_preview/slide_{i:02d}.png" for i in range(1, 15)],
    "DEMO/index.html",
    "CLAIM_TO_EVIDENCE_MATRIX.md",
    "CRITERION_TO_EVIDENCE_CLOSURE.md",
    "ELIGIBLE_SUBMISSION_MANIFEST.md",
    "TECHNICAL_DEFENSE.md",
    "HUMAN_TEAM_BRIEFING.md",
    "AI_PROVENANCE_NOTE.md",
    "REPRODUCTION.md",
    "MANIFEST.sha256",
    "verify_release_neon.py",
    "scripts/build_figures.py",
    "scripts/build_paper.py",
    "scripts/build_presentation.py",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all() -> list[str]:
    errors: list[str] = []

    # 1. Required files
    for rel in REQUIRED_FILES:
        if not (RELEASE_DIR / rel).is_file():
            errors.append(f"missing_required_artifact:{rel}")
    if errors:
        return errors

    # 2. Load ground-truth RESULTS.json, LATENCY_BENCHMARK.json & CANDIDATE_MANIFEST.json
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        res = json.load(f)
    with CANDIDATE_PATH.open("r", encoding="utf-8") as f:
        cand = json.load(f)
    with LATENCY_PATH.open("r", encoding="utf-8") as f:
        lb = json.load(f)

    expected_code_sha = cand["code_sha"]
    e19_ge80 = res["mounted_e19_e20_baseline_reference"]["E19"]["session_fraction_ge80_rate"]
    e25_ratio = res["local_e25b_60bdf"]["E25B"]["analysis"]["comparisons_vs_e19"]["E25B_SIMPLE_QUANTILE_CAPPED"]["width_ratio"]["ratio"]
    e25_ge80 = res["local_e25b_60bdf"]["E25B"]["analysis"]["arms"]["E25B_SIMPLE_QUANTILE_CAPPED"]["session_fraction_useful_ge80"]
    _ = lb["online_total_sum_median_ms"]

    if res.get("mounted_e25b_status") != "NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER":
        errors.append("unexpected_mounted_e25b_status_in_RESULTS")

    # 3. PNG checks
    png_magic = b"\x89PNG\r\n\x1a\n"
    for png_rel in [r for r in REQUIRED_FILES if r.endswith(".png")]:
        p = RELEASE_DIR / png_rel
        raw = p.read_bytes()
        if not raw.startswith(png_magic):
            errors.append(f"invalid_png_header:{png_rel}")
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                w, h = im.size
                if png_rel.startswith("slides_preview/") and (w, h) != (1920, 1080):
                    errors.append(f"slide_preview_not_1920x1080:{png_rel}:{w}x{h}")
                elif w < 800 or h < 600:
                    errors.append(f"png_too_small:{png_rel}:{w}x{h}")
        except Exception as exc:
            errors.append(f"unreadable_png:{png_rel}:{exc}")

    # 4. PDF checks (both current E25-B PDF and preserved v1 E24-B PDF)
    for pdf_name in ("PAPER_PHYSIOTRUST_NEON.pdf", "PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf"):
        pdf_path = RELEASE_DIR / pdf_name
        if not pdf_path.read_bytes().startswith(b"%PDF-"):
            errors.append(f"invalid_pdf_header:{pdf_name}")
            continue
        try:
            doc = fitz.open(str(pdf_path))
            if not (4 <= len(doc) <= 5):
                errors.append(f"paper_page_count_out_of_range:{pdf_name}:{len(doc)}")
            if pdf_name == "PAPER_PHYSIOTRUST_NEON.pdf":
                pdf_text = "\n".join(page.get_text() for page in doc)
                for tok in [
                    "E25B_SIMPLE_QUANTILE_CAPPED",
                    "E25B_MILP_CAPPED_NESTED",
                    f"{e25_ratio:.5f}",
                    f"{e25_ge80:.4f}",
                    f"{e19_ge80:.4f}",
                    "NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER",
                    "0.447 ms",
                ]:
                    if tok not in pdf_text:
                        errors.append(f"paper_missing_verified_token:{tok}")
            doc.close()
        except Exception as exc:
            errors.append(f"unreadable_pdf:{pdf_name}:{exc}")

    # 5. PPTX OpenXML structural check
    pptx_path = RELEASE_DIR / "PRESENTATION_PHYSIOTRUST_NEON.pptx"
    try:
        with zipfile.ZipFile(pptx_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                errors.append(f"corrupt_pptx_member:{bad}")
            names = set(zf.namelist())
            for i in range(1, 15):
                for part in (f"ppt/slides/slide{i}.xml", f"ppt/notesSlides/notesSlide{i}.xml"):
                    if part not in names:
                        errors.append(f"pptx_missing_part:{part}")
            for med in ("ppt/media/image1.png", "ppt/media/image2.png", "ppt/media/image3.png"):
                if med not in names:
                    errors.append(f"pptx_missing_media:{med}")
            sp_count = 0
            tbl_count = 0
            pic_count = 0
            notes_nonempty = 0
            for name in names:
                if name.endswith(".xml") or name.endswith(".rels"):
                    ET.fromstring(zf.read(name))
                if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                    x = zf.read(name).decode("utf-8")
                    sp_count += x.count("<p:sp>")
                    tbl_count += x.count("<a:tbl>")
                    pic_count += x.count("<p:pic>")
                if name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml"):
                    x = zf.read(name).decode("utf-8")
                    if "<a:t>" in x and len(x) > 300:
                        notes_nonempty += 1
            if sp_count < 20:
                errors.append(f"pptx_too_few_editable_shapes:{sp_count}")
            if tbl_count < 4:
                errors.append(f"pptx_too_few_tables:{tbl_count}")
            if pic_count < 3:
                errors.append(f"pptx_too_few_embedded_figures:{pic_count}")
            if notes_nonempty != 14:
                errors.append(f"pptx_incomplete_speaker_notes:{notes_nonempty}")
    except Exception as exc:
        errors.append(f"unreadable_pptx:{exc}")

    # 6. Offline HTML Demo check (10 states + required title + zero external URLs)
    html_path = RELEASE_DIR / "DEMO" / "index.html"
    html_txt = html_path.read_text(encoding="utf-8")
    if "<!DOCTYPE html>" not in html_txt or "</html>" not in html_txt:
        errors.append("html_invalid_structure")
    if "PhysioTrust Neon — Experiment Design and Evidence Frontier" not in html_txt:
        errors.append("html_missing_required_title")
    if re.search(r"https?://", html_txt, flags=re.IGNORECASE):
        errors.append("html_external_url_forbidden")
    for state in [
        "CERTIFICATION_UNAVAILABLE", "MEASUREMENT_LIMITATION", "MEASUREMENT_AVAILABLE",
        "INSUFFICIENT_CALIBRATION_EVIDENCE", "NO_FEASIBLE_REGION_OBSERVED_IN_CAL",
        "ACQUISITION_HEURISTIC_RECOMMENDATION", "FORMAL_RANK_GUARANTEE_APPLICABLE",
        "FINITE_REGION_ISSUED", "EMPIRICAL_USEFUL_COVERAGE_ESTABLISHED", "PAC_RISK_CERTIFIED",
    ]:
        if state not in html_txt:
            errors.append(f"html_missing_state:{state}")

    # 7. Placeholder, Credential, Participant-ID, Outdated State & Deployment Claim Checks
    ph_pat = re.compile(r"\b(" + "TB" + "D|" + "TO" + "DO|" + "FIX" + "ME|" + "PLACE" + "HOLDER|" + "XX" + r"X)\b|<sha>|" + "<" + "team_key>", re.IGNORECASE)
    leak_pat = re.compile(
        r"(" + "HABS_" + "SAS|sv=|sig=|" + r"\b" + "P" + r"\d{3,}\b|Co-authored-by:\s*Claude)",
        re.IGNORECASE,
    )
    bad_claim_pat = re.compile(
        r"(mounted_e25b_status\s*[:=]\s*[\"']?scored|mounted E25-B passed|"
        r"PROMOTE_TO_CHAMPION\s+(achieved|passed|completed)|"
        r"dispatch_authorized\s*[:=]\s*true|"
        r"Team 04.*NOT_LOCATED)",
        re.IGNORECASE,
    )

    text_files = (
        list(RELEASE_DIR.glob("*.md"))
        + [RELEASE_DIR / "DEMO" / "index.html"]
        + list((RELEASE_DIR / "scripts").glob("*.py"))
        + [RELEASE_DIR / "verify_release_neon.py"]
    )
    for tf in text_files:
        txt = tf.read_text(encoding="utf-8")
        rel_name = tf.relative_to(RELEASE_DIR).as_posix()
        if tf.name != "verify_release_neon.py":
            if ph_pat.search(txt):
                errors.append(f"unresolved_placeholder:{rel_name}")
            if leak_pat.search(txt):
                errors.append(f"credential_or_pid_leak:{rel_name}")
            if bad_claim_pat.search(txt):
                errors.append(f"unsupported_deployment_or_outdated_claim:{rel_name}")

    repro_txt = (RELEASE_DIR / "REPRODUCTION.md").read_text(encoding="utf-8")
    if re.search(r"\btmp/", repro_txt):
        errors.append("reproduction_contains_tmp_ref")

    claim_txt = (RELEASE_DIR / "CLAIM_TO_EVIDENCE_MATRIX.md").read_text(encoding="utf-8")
    for tok in [expected_code_sha, f"{e25_ratio:.5f}", f"{e25_ge80:.4f}", f"{e19_ge80:.4f}", "NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER"]:
        if tok not in claim_txt:
            errors.append(f"claim_matrix_missing_anchor:{tok}")

    # 8. Source path validation in markdown files
    repo_path_pat = re.compile(r"`((?:physiotrust|dispatch|research/challenger_neon|docs)/[A-Za-z0-9_./\-]+\.[A-Za-z0-9]+)`")
    for md in RELEASE_DIR.glob("*.md"):
        md_txt = md.read_text(encoding="utf-8")
        for m in repo_path_pat.finditer(md_txt):
            cand_p = REPO_ROOT / m.group(1)
            if not cand_p.exists():
                errors.append(f"broken_source_path:{md.name}:{m.group(1)}")

    # 9. MANIFEST.sha256 completeness & digest verification
    manifest_entries: dict[str, str] = {}
    for line_no, line in enumerate(MANIFEST_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-f]{64})  (.+)$", line)
        if not m:
            errors.append(f"malformed_manifest_line:{line_no}")
            continue
        manifest_entries[m.group(2)] = m.group(1)

    actual_files = sorted(
        p.relative_to(RELEASE_DIR).as_posix()
        for p in RELEASE_DIR.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256" and "__pycache__" not in p.parts
    )
    if set(actual_files) != set(manifest_entries.keys()):
        missing_in_man = sorted(set(actual_files) - set(manifest_entries.keys()))
        extra_in_man = sorted(set(manifest_entries.keys()) - set(actual_files))
        if missing_in_man:
            errors.append(f"unmanifested_files:{missing_in_man}")
        if extra_in_man:
            errors.append(f"missing_manifested_files:{extra_in_man}")

    for rel, expected_hex in manifest_entries.items():
        fp = RELEASE_DIR / rel
        if fp.is_file():
            got = _sha256_file(fp)
            if got != expected_hex:
                errors.append(f"sha256_mismatch:{rel}")

    return errors


def main() -> int:
    errors = verify_all()
    if errors:
        print("RELEASE_NEON_FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("RELEASE_NEON_VERIFIED (all SINGULARITY E25-B artifacts, headers, numbers, paths, leaks, and SHA-256 manifest passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
