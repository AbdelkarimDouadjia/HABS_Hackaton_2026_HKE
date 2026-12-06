"""PHYSIO-DYNAMICS population: local day-1 recordings, pinned non-C1 policy (C1, masked and ambiguous codes excluded)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from physiotrust.raw import cohort_filter as C, extract as X  # noqa: E402

ROOT = Path("C:/Users/pc/Desktop/Hackathon_Habs/HABS_Hackaton_2026_HKE/sample")
CFG = json.loads((HERE.parents[3] / "physiotrust" / "method" / "protocol.json").read_text(encoding="utf-8"))


def recordings():
    excluded, evidence = C.mounted_exclusions(ROOT)
    recs, counts, _ = X.inventory(ROOT, excluded, prospective=True)
    recs = [r for r in recs if C.cohort(r.trials[0]["cohort"]) not in (None, "1")]
    assert all(r.trials[0]["participant_id"] not in excluded for r in recs)
    return recs, {"exclusion_evidence": {k: v for k, v in evidence.items() if not isinstance(v, (set, frozenset))},
                  "inventory": {k: (dict(v) if hasattr(v, "items") else v) for k, v in counts.items()},
                  "eligible_recordings": len(recs)}
