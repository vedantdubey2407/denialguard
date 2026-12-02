"""Symbolic payer-policy checks run before a claim is submitted.

These mirror explicit payer rules and return actionable fixes. They are the
'symbolic' half of the decision layer; the ML model covers patterns the rules miss.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import policy


@dataclass
class RuleHit:
    carc: str
    message: str
    fix: str


def check_claim(claim: dict) -> list[RuleHit]:
    hits: list[RuleHit] = []
    payer = policy.PAYERS.get(claim["payer"])
    cpt = claim["cpt"]
    if payer is None or cpt not in policy.PROCEDURES:
        return [RuleHit("CO-16", "Unknown payer or procedure code.", "Verify payer and CPT code.")]

    if cpt in payer["prior_auth"] and not claim.get("prior_auth_on_file"):
        hits.append(RuleHit("CO-197", f"{claim['payer']} requires prior authorization for CPT {cpt}.",
                            "Obtain and attach prior authorization before submission."))
    if claim["icd10"] not in policy.SUPPORTED_DX[cpt]:
        hits.append(RuleHit("CO-11", f"Diagnosis {claim['icd10']} does not support CPT {cpt}.",
                            "Review coding; confirm the primary diagnosis documented for this service."))
    if claim.get("days_to_submit", 0) > payer["timely_filing_days"]:
        hits.append(RuleHit("CO-29", f"Past {claim['payer']}'s {payer['timely_filing_days']}-day filing limit.",
                            "Check for a valid late-filing exception; otherwise expect denial."))
    if claim.get("documentation_score", 1.0) < 0.60:
        hits.append(RuleHit("CO-16", "Clinical documentation appears incomplete.",
                            "Complete missing documentation fields before submission."))
    return hits
