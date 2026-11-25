# Generated from research/h100/cohort_filter.py at 56bb131de33c by physiotrust/tools/vendor_raw.py (eye-free raw fork).
# Do not edit by hand: change the generator and regenerate.
"""Metadata-only exclusions for the pinned non-C1 research population."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import re

PINNED_TABLES = {
    "participants_train.csv": "07377e3eb5e972c6a283c0ec2a38665c561426a24cdcfddf50d54665dd92a9b5",
    "labels_train.csv": "c981a6836dfcd6af2b4c68ca3fab0283453f934522217b7b5c66e03119430fcd",
}
POLICY_ID = "pinned_release_non_c1_v1"
C1_PROTOCOLS = {"perfumfemme2025"}
MASKED = "TESTSUBJECT"
CODE = re.compile(r"P[0-9]+")


@dataclass
class Policy:
    cohorts: dict
    c1: frozenset
    ambiguous: frozenset
    masked: frozenset
    evidence: dict

    @property
    def excluded(self):
        return self.c1 | self.ambiguous | self.masked


def verify_exclusion_proof(report):
    covered = ("protected_codes_checked", "protected_codes_covered_by_c1_exclusion",
               "protected_codes_c1_in_participant_table", "protected_codes_c1_in_trial_table",
               "protected_codes_with_verified_day2_session_identity")
    if (report.get("policy") != POLICY_ID or report.get("source_metadata_sha256") != PINNED_TABLES
            or report.get("passed") is not True or report.get("protected_codes_not_covered") != 0
            or any(report.get(key) != 36 for key in covered)):
        raise ValueError("The mounted cohort-exclusion proof is absent or invalid")


def mounted_exclusions(root):
    proof_path = Path(__file__).with_name("cohort_exclusion_proof.json")
    proof = json.loads(proof_path.read_text(encoding="utf-8-sig"))
    verify_exclusion_proof(proof)
    policy, _, _ = read_assignments(root)
    if len(policy.c1) != proof["c1_recorded_codes_excluded"]:
        raise ValueError("The protected cohort count differs from the audited release")
    blocked, session_checks = session_exclusions(root, policy)
    return policy.excluded | blocked, policy.evidence | session_checks | {
        "frozen_protection_proof_passed": True,
        "protected_codes_proved_excluded_in_local_audit": proof["protected_codes_checked"],
        "eligible_cohorts_after_metadata_filter": sorted(set(
            c for code, c in policy.cohorts.items() if code not in blocked)),
    }


def cohort(value):
    match = re.fullmatch(r"(?:c)?([1-9][0-9]*)", str(value).strip().casefold())
    return match[1] if match else None


def read_assignments(root, pin=True):
    by_table = {}
    invalid, masked = set(), set()
    hashes = {}
    invalid_rows = Counter()
    for name, expected in PINNED_TABLES.items():
        path = root / name
        payload = path.read_bytes()
        sha = sha256(payload).hexdigest()
        hashes[name] = sha
        if pin and sha != expected:
            raise ValueError("Mounted cohort metadata differs from the audited release")
        results = defaultdict(set)
        fields = (
            ("cohort", "age", "gender") if name == "participants_train.csv" else
            ("cohort", "rating_arousal", "rating_valence", "final_emotion_label")
        )
        rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
        if not set(("participant_id", *fields)).issubset(rows.fieldnames or []):
            raise ValueError("Required cohort or mask columns are unavailable")
        for row in rows:
            pid = (row["participant_id"] or "").strip()
            if not CODE.fullmatch(pid):
                invalid_rows[name] += 1
                continue
            if any((row[key] or "").strip().upper() == MASKED for key in fields):
                masked.add(pid)
            value = cohort(row["cohort"])
            if value is None:
                invalid.add(pid)
            else:
                results[pid].add(value)
        by_table[name] = results
    part, trials = by_table["participants_train.csv"], by_table["labels_train.csv"]
    codes = part.keys() | trials.keys() | invalid | masked
    combined = {pid: part.get(pid, set()) | trials.get(pid, set()) for pid in codes}
    mixed = {pid for pid in codes if len(combined[pid]) > 1}
    ambiguous = invalid | mixed | {pid for pid in codes if pid not in part or pid not in trials}
    c1 = frozenset(pid for pid, values in combined.items() if "1" in values)
    accepted = codes - c1 - ambiguous - masked
    return Policy({pid: next(iter(combined[pid])) for pid in accepted}, c1, frozenset(ambiguous), frozenset(masked), {
        "policy": POLICY_ID, "source_metadata_sha256": hashes,
        "observed_recorded_codes": len(codes), "labeled_codes_before_cohort_exclusion": len(trials.keys() - masked),
        "c1_recorded_codes_excluded": len(c1), "ambiguous_recorded_codes_excluded": len(ambiguous),
        "masked_recorded_codes_excluded": len(masked), "mixed_cohort_recorded_codes_excluded": len(mixed),
        "c1_mixed_codes_excluded": len(c1 & mixed), "invalid_code_rows": dict(invalid_rows),
        "non_c1_codes_passing_table_checks": len(accepted),
    }), part, trials


def sidecar_agrees(path, pid, day, assigned):
    """Only event metadata and the export identity are checked here."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        export = meta["dataset_export"]
        if export.get("participant_id") != pid or export.get("day") != f"day{day}":
            return False
        if "emotion-video" not in export.get("segments", {}) or not isinstance(meta.get("events"), list):
            return False
        if str(export.get("protocol", "")).strip().casefold() in C1_PROTOCOLS and assigned != "1":
            return False
        return all("cohort" not in section or cohort(section["cohort"]) == assigned
                   for section in (meta, export))
    except (ValueError, KeyError, AttributeError, OSError, TypeError):
        return False


def session_exclusions(root, policy):
    ambiguous = set()
    checked, missing = 0, 0
    tree = root / "PREPROCESSED"
    if not tree.is_dir():
        raise ValueError("The PREPROCESSED dataset tree is unavailable")
    for folder in tree.iterdir():
        code = folder.name
        if not folder.is_dir() or code not in policy.cohorts:
            continue
        for bdf in folder.glob("*_task-emotion-video_multimodal.bdf"):
            match = re.fullmatch(r"(P[0-9]+)_day-([1-9][0-9]*)_task-emotion-video_multimodal.bdf", bdf.name)
            if not match or match[1] != code:
                ambiguous.add(code)
                continue
            metadata = folder / f"{code}_day-{match[2]}_metadata.json"
            if not metadata.is_file():
                missing += 1
                continue  # Missing triplet cannot be opened by the extractor.
            checked += 1
            if not sidecar_agrees(metadata, code, int(match[2]), policy.cohorts[code]):
                ambiguous.add(code)
    return frozenset(ambiguous), {"session_identity_sidecars_checked": checked,
                                 "session_identity_sidecars_missing": missing,
                                 "additional_codes_excluded_for_conflicting_session_metadata": len(ambiguous)}


def audit_reserve(roles, policy, part, trials, metadata_tree):
    verified = set()
    for code in roles:
        path = metadata_tree / code / f"{code}_day-2_metadata.json"
        if sidecar_agrees(path, code, 2, "1"):
            verified.add(code)
    return {
        **policy.evidence, "protected_codes_checked": len(roles),
        "protected_codes_c1_in_participant_table": sum("1" in part.get(code, ()) for code in roles),
        "protected_codes_c1_in_trial_table": sum("1" in trials.get(code, ()) for code in roles),
        "protected_codes_with_verified_day2_session_identity": len(verified),
        "protected_codes_covered_by_c1_exclusion": len(roles & policy.c1),
        "protected_codes_not_covered": len(roles - policy.c1),
        "passed": roles <= policy.c1 and roles == verified and all(
            "1" in part.get(code, ()) and "1" in trials.get(code, ()) for code in roles),
    }
