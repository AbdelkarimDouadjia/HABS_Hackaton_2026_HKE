"""Flagship executable Neuro-AI researcher workflow demonstration (OMEGA / EMPIRICAL CLOSURE).

Runs end-to-end without fabricated physiology:
  1. Verified available-coordinate physiological prediction (loaded from E3-E5 receipt).
  2. Formal identifiability boundary (persistent level vs reactivity / gain).
  3. Hierarchical & session-fraction predictive assurance (m=29 finite vs m=8 unbounded).
  4. Insufficient-evidence detection (underpowered m=8 risk control + disconnected contrast graph).
  5. Exact rational Fraction minimum-cost next-observation acquisition plan + blocked campaign ledger.

Run:
    python -B -m physiotrust.tools.research_workflow_demo [--out demo_output.json]
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from physiotrust import campaign_e19 as C19
from physiotrust.design import identifiability as ID
from physiotrust.design import verdict as V
from physiotrust.interfaces import evidence_planner as EP
from physiotrust.interfaces import query_scope as QS


def run_workflow(
    *,
    e3_e5_receipt: str = EP.RECEIPT,
    e19_receipt: str | Path | None = None,
    e20_receipt: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the five-step evidence workflow and return strict JSON-safe output."""
    # Step 1: Verified available-coordinate physiological prediction (receipt-backed)
    prediction_step = EP.prediction_identification(receipt=e3_e5_receipt, expected=0.931744)

    # Step 2: Explicit biological unidentifiability under the observational multi-day protocol
    identifiability_step = ID.identification({
        "sessions_per_person": 2,
        "gain_reference": False,
        "repeated_videos": False,
        "within_theme_share": 0.039,
        "noise_scale_persistent": None,
    })

    # Step 3: Participant-bag HCP & session-fraction predictive assurance (finite vs unbounded)
    bags_sufficient = {f"subj_{i:02d}": [0.40 + 0.03 * i, 0.45 + 0.03 * i, 0.50 + 0.03 * i, 0.55 + 0.03 * i, 0.60 + 0.03 * i] for i in range(29)}
    bags_small = {f"subj_{i:02d}": [0.40 + 0.03 * i, 0.50 + 0.03 * i, 0.60 + 0.03 * i, 0.70 + 0.03 * i, 0.80 + 0.03 * i] for i in range(8)}
    assurance_sufficient = C19.session_fraction_quantile(bags_sufficient, epsilon=0.20, delta=0.10)
    assurance_insufficient = C19.session_fraction_quantile(bags_small, epsilon=0.20, delta=0.10)
    unbounded_demo = EP.unbounded_interval_demo()

    # Step 4: Insufficient-evidence detection (risk nonvacuity & disconnected stimulus graph)
    risk_vacuous = EP.selective_risk_feasibility(m_participants=8, beta=0.10)
    risk_nonvacuous = EP.selective_risk_feasibility(m_participants=29, beta=0.05)
    disconnected_contrast = EP.disconnected_demo()

    # Step 5: Exact Fraction minimum-cost next-observation acquisition recommendation
    # Candidate participant blocks: (exact precision gain, block cost, max blocks available)
    exact_next_observation = V.min_cost_completion(
        items=[
            (Fraction(1, 3), 2, 4),  # direct within-theme pair block
            (Fraction(1, 2), 3, 2),  # multi-clip bridge block
        ],
        need=Fraction(1, 1),
    )

    # Honest campaign status ledger (never promotes synthetic or unrun campaigns)
    ledger = EP.campaign_status_ledger(e19_receipt=e19_receipt, e20_receipt=e20_receipt)

    return QS.strict({
        "workflow": "PhysioTrust End-to-End Scientific Decision Workflow",
        "step_1_physiological_prediction": prediction_step,
        "step_2_biological_identifiability": {
            k: {"status": v[0], "detail": v[1]} for k, v in identifiability_step.items()
        },
        "step_3_predictive_assurance": {
            "sufficient_m29_session_fraction_80_at_90": {
                "effective_participants": assurance_sufficient["effective_groups"],
                "q": assurance_sufficient["q"],
                "is_infinite": assurance_sufficient["is_infinite"],
            },
            "underpowered_m8_session_fraction_80_at_90": {
                "effective_participants": assurance_insufficient["effective_groups"],
                "is_infinite": assurance_insufficient["is_infinite"],
            },
            "unbounded_coordinate_record": unbounded_demo,
        },
        "step_4_insufficient_evidence_detection": {
            "risk_control_m8_beta_0p10": risk_vacuous,
            "risk_control_m29_beta_0p05": risk_nonvacuous,
            "disconnected_contrast_graph": disconnected_contrast,
        },
        "step_5_next_observation_recommendation": {
            "exact_fraction_min_cost_completion": exact_next_observation,
            "recommended_bridging_action": disconnected_contrast["quantities"],
            "campaign_status_ledger": ledger,
        },
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = run_workflow()
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
