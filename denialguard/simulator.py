"""Synthetic claim generator with a known denial mechanism.

Every claim is generated from the policy tables in `policy.py`. The payer's
adjudication outcome follows explicit, documented rules plus noise, so the
"true" reasons behind each denial are known and models can be checked against them.
All data is SYNTHETIC. Nothing here describes real patients or real payers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import policy

SPECIALTY_FOR = {
    "70553": "Radiology", "72148": "Radiology", "71046": "Radiology", "77067": "Radiology",
    "93306": "Cardiology", "45378": "Gastroenterology", "29881": "Orthopedics",
    "99214": "Primary Care", "80053": "Primary Care", "97110": "Physical Therapy",
}


def generate_claims(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cpts = list(policy.PROCEDURES)
    payers = list(policy.PAYERS)
    all_dx = list(policy.DIAGNOSES)
    rows = []
    for i in range(n):
        cpt = cpts[rng.integers(len(cpts))]
        payer = payers[rng.integers(len(payers))]
        rules = policy.PAYERS[payer]

        # 90% of claims carry a diagnosis that supports the procedure.
        supported = sorted(policy.SUPPORTED_DX[cpt])
        if rng.random() < 0.90:
            dx = supported[rng.integers(len(supported))]
        else:
            others = [d for d in all_dx if d not in policy.SUPPORTED_DX[cpt]]
            dx = others[rng.integers(len(others))]

        pa_required = cpt in rules["prior_auth"]
        pa_on_file = bool(pa_required and rng.random() < 0.85) or (not pa_required and rng.random() < 0.10)
        doc_score = float(np.clip(rng.beta(8, 2), 0, 1))  # documentation completeness 0..1
        days_to_submit = int(rng.gamma(2.0, 20.0))
        age = int(rng.integers(18, 90))
        pos = ["11", "22", "24"][rng.integers(3)]
        billed = round(policy.PROCEDURES[cpt]["base_cost"] * rng.lognormal(0, 0.25), 2)

        reasons = []
        if pa_required and not pa_on_file and rng.random() < 0.90:
            reasons.append("CO-197")
        if dx not in policy.SUPPORTED_DX[cpt] and rng.random() < 0.80:
            reasons.append("CO-11")
        if doc_score < 0.60 and rng.random() < 0.70:
            reasons.append("CO-16")
        if days_to_submit > rules["timely_filing_days"] and rng.random() < 0.95:
            reasons.append("CO-29")
        if dx in policy.WEAK_DX_FOR.get(cpt, set()) and doc_score < 0.80 and rng.random() < 0.40:
            reasons.append("CO-50")
        if not reasons and rng.random() < 0.02:  # unexplained background denials
            reasons.append("CO-16")

        rows.append({
            "claim_id": f"CLM{i:06d}",
            "payer": payer,
            "cpt": cpt,
            "icd10": dx,
            "specialty": SPECIALTY_FOR[cpt],
            "place_of_service": pos,
            "patient_age": age,
            "billed_amount": billed,
            "prior_auth_on_file": int(pa_on_file),
            "documentation_score": round(doc_score, 3),
            "days_to_submit": days_to_submit,
            "denied": int(bool(reasons)),
            "denial_reasons": "|".join(reasons),
        })
    return pd.DataFrame(rows)
