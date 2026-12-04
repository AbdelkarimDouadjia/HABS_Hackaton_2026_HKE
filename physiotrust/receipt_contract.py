"""Shared versioned fail-closed receipt schema and trusted-provenance contract (PROJECT OMEGA).

Separates:
  - strict JSON parsing & schema validation (rejects nested duplicate keys, NaN/Inf, overflow, bool coercion);
  - explicit tagged unbounded serialization (`+inf` / `-inf` distinguishable from `None` missingness);
  - integrity digests (file immutability) vs external trusted execution provenance (organizer retrieval boundary).

A self-declared JSON field (`mode: "organizer_mount"`) never authenticates empirical evidence on its own.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "physiotrust.receipt_contract/1"
PROVENANCE_VERSION = "physiotrust.trusted_provenance/1"
TRUSTED_PROVENANCE_SOURCE = "organizer_artifact_retrieval"
AUTHORIZED_POPULATION_SCOPE = "pinned_release_non_c1_v1"
UNBOUNDED_TAG_KEY = "__physiotrust_unbounded__"
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")

TRUST_BOUNDARY_NOTE = (
    "Integrity digests verify artifact immutability; trusted empirical provenance requires an external "
    "organizer_artifact_retrieval envelope matching on-disk artifact bytes, execution SHA, protocol hash, "
    "scorer revision, and independent GO_TECHNICAL decision. This boundary does not defend against "
    "compromise of the trusted organizer execution environment itself."
)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant {name!r}")


def _finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite numeric literal {raw!r} (overflow or Infinity)")
    return val


def strict_load_json(path: str | Path) -> dict[str, Any]:
    """Parse JSON strictly: rejects duplicate keys at any nesting depth, NaN/Inf constants, and float overflow."""
    text = Path(path).read_text(encoding="utf-8")
    obj = json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_reject_dup_keys,
    )
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def has_nonfinite(obj: Any) -> bool:
    """Recursively detect non-finite float values (NaN, +inf, -inf) inside in-memory objects."""
    if isinstance(obj, dict):
        return any(has_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(has_nonfinite(v) for v in obj)
    if isinstance(obj, float):
        return not math.isfinite(obj)
    return False


def exact_int(value: Any, *, lo: int = 0, hi: int | None = None) -> int | None:
    """Return int iff `type(value) is int` within bounds; strictly rejects booleans and floats."""
    if type(value) is not int:
        return None
    if value < lo or (hi is not None and value > hi):
        return None
    return value


def exact_bool(value: Any) -> bool | None:
    """Return bool iff `type(value) is bool`; rejects ints and strings."""
    return value if type(value) is bool else None


def exact_finite_float(value: Any, *, lo: float | None = None, hi: float | None = None) -> float | None:
    """Return float iff `type(value) in (int, float)` (never bool) and finite within [lo, hi]."""
    if type(value) not in (int, float):
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        return None
    return v


def encode_unbounded(value: float | None) -> float | dict[str, str] | None:
    """Serialize mathematical +/-inf distinctly from None/NaN missingness."""
    if value is None:
        return None
    if type(value) is bool:
        raise ValueError("boolean cannot be encoded as mathematical threshold")
    v = float(value)
    if math.isnan(v):
        return None
    if math.isinf(v):
        return {UNBOUNDED_TAG_KEY: "+inf" if v > 0 else "-inf"}
    return v


def decode_unbounded(item: Any) -> float | None:
    """Round-trip decoder matching encode_unbounded; rejects bools and malformed tags."""
    if item is None:
        return None
    if isinstance(item, dict):
        if set(item.keys()) != {UNBOUNDED_TAG_KEY}:
            raise ValueError(f"invalid tagged unbounded object: {item!r}")
        tag = item[UNBOUNDED_TAG_KEY]
        if tag == "+inf":
            return math.inf
        if tag == "-inf":
            return -math.inf
        raise ValueError(f"invalid unbounded sign tag: {tag!r}")
    if type(item) not in (int, float):
        raise ValueError(f"expected finite number, None, or unbounded tag; got {type(item).__name__}")
    v = float(item)
    if not math.isfinite(v):
        raise ValueError("raw non-finite float must use explicit unbounded tag")
    return v


def verify_trusted_provenance(
    receipt_path: str | Path,
    receipt: dict[str, Any],
    provenance_path: str | Path | None,
    *,
    expected_campaign: str,
    expected_protocol_lf_sha256: str,
    expected_code_sha256: str,
    expected_scorer_revision: str,
) -> dict[str, Any]:
    """Verify external organizer-retrieved execution provenance bound to exact on-disk receipt bytes."""
    if provenance_path is None:
        return {
            "verified": False,
            "problems": ["missing_external_trusted_provenance"],
            "trust_boundary": TRUST_BOUNDARY_NOTE,
        }

    try:
        prov = strict_load_json(provenance_path)
    except (OSError, ValueError, TypeError) as err:
        return {
            "verified": False,
            "problems": [f"unreadable_trusted_provenance:{type(err).__name__}"],
            "trust_boundary": TRUST_BOUNDARY_NOTE,
        }

    problems: list[str] = []
    if prov.get("schema_version") != PROVENANCE_VERSION:
        problems.append("provenance:unsupported_schema_version")
    if prov.get("provenance_source") != TRUSTED_PROVENANCE_SOURCE:
        problems.append("provenance:untrusted_source")
    if prov.get("campaign_id") != expected_campaign:
        problems.append("provenance:campaign_id_mismatch")

    exec_rev = prov.get("execution_revision")
    if not isinstance(exec_rev, str) or not _SHA40_RE.fullmatch(exec_rev):
        problems.append("provenance:invalid_execution_revision")

    if prov.get("protocol_lf_sha256") != expected_protocol_lf_sha256:
        problems.append("provenance:protocol_lf_sha256_mismatch")
    if receipt.get("protocol_lf_sha256") != prov.get("protocol_lf_sha256"):
        problems.append("provenance:receipt_protocol_sha_mismatch")

    if prov.get("code_sha256") != expected_code_sha256:
        problems.append("provenance:code_sha256_mismatch")
    if receipt.get("code_sha256") != prov.get("code_sha256"):
        problems.append("provenance:receipt_code_sha_mismatch")

    if prov.get("scorer_revision") != expected_scorer_revision:
        problems.append("provenance:scorer_revision_mismatch")
    if prov.get("authorized_population_scope") != AUTHORIZED_POPULATION_SCOPE:
        problems.append("provenance:unauthorized_population_scope")

    for req_str in ("organizer_job_id", "organizer_workflow_run_id"):
        val = prov.get(req_str)
        if not isinstance(val, str) or not val.strip():
            problems.append(f"provenance:missing_{req_str}")

    if exact_bool(prov.get("required_stages_completed")) is not True:
        problems.append("provenance:required_stages_not_completed")
    if exact_bool(prov.get("sha256sums_verified")) is not True:
        problems.append("provenance:sha256sums_not_verified")
    if prov.get("independent_validation_decision") != "GO_TECHNICAL":
        problems.append("provenance:missing_independent_go_technical")

    art = prov.get("artifact_sha256")
    rec_sha_prov = art.get("receipt") if isinstance(art, dict) else None
    if not isinstance(rec_sha_prov, str) or not _SHA64_RE.fullmatch(rec_sha_prov):
        problems.append("provenance:invalid_receipt_digest")
    else:
        try:
            actual_bytes_sha = hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
            if actual_bytes_sha != rec_sha_prov:
                problems.append("provenance:receipt_file_digest_mismatch")
        except OSError:
            problems.append("provenance:receipt_file_unreadable")

    return {
        "verified": len(problems) == 0,
        "problems": sorted(set(problems)),
        "execution_revision": exec_rev if len(problems) == 0 else None,
        "organizer_job_id": prov.get("organizer_job_id") if len(problems) == 0 else None,
        "organizer_workflow_run_id": prov.get("organizer_workflow_run_id") if len(problems) == 0 else None,
        "trust_boundary": TRUST_BOUNDARY_NOTE,
    }
