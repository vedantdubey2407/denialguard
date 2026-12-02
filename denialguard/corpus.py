"""Policy corpus for retrieval.

Passages are generated from the same (FICTIONAL) payer rules the simulator and
rule layer use, so retrieval, rules and data stay consistent. Each passage has a
stable ID that appeal letters must cite.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import policy

PAYER_CODE = {
    "Northwind Health": "NWH", "Bluepeak Insurance": "BPI", "Crescent Care": "CRC",
    "Harbor Mutual": "HBM", "Summit Benefit Plan": "SBP",
}


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    payer: str | None = None          # None = applies to all payers
    cpt: str | None = None
    topics: frozenset[str] = field(default_factory=frozenset)


def build_corpus() -> list[Passage]:
    out: list[Passage] = []
    for payer, rules in policy.PAYERS.items():
        code = PAYER_CODE[payer]
        out.append(Passage(
            f"{code}-TF", f"{payer}: timely filing",
            f"{payer} requires claims to be received within {rules['timely_filing_days']} days of the date of service. "
            "Late claims may be reconsidered only with proof of timely original submission, such as a clearinghouse "
            "acceptance report, or when the delay resulted from retroactive eligibility.",
            payer, None, frozenset({"CO-29"})))
        out.append(Passage(
            f"{code}-DOC", f"{payer}: documentation requirements",
            f"{payer} requires that claims for diagnostic and surgical services be supported by a signed clinical note "
            "stating the presenting symptoms, relevant history, prior treatment and the reason the service was ordered. "
            "Claims missing required documentation may be resubmitted with the complete record.",
            payer, None, frozenset({"CO-16", "CO-50"})))
        out.append(Passage(
            f"{code}-APL", f"{payer}: appeal rights",
            f"Providers may file a first-level appeal with {payer} within 60 days of the denial notice. The appeal must "
            "identify the claim, state the reason the denial is incorrect, and include supporting clinical documentation "
            "and any authorization reference.",
            payer, None, frozenset({"CO-197", "CO-11", "CO-16", "CO-29", "CO-50"})))
        for cpt in sorted(rules["prior_auth"]):
            out.append(Passage(
                f"{code}-PA-{cpt}", f"{payer}: prior authorization for CPT {cpt}",
                f"{payer} requires prior authorization for CPT {cpt} ({policy.PROCEDURES[cpt]['desc']}). When the service "
                "was performed urgently, the provider may request retrospective authorization within 14 days of the "
                "date of service; an approved retrospective authorization satisfies this requirement on appeal.",
                payer, cpt, frozenset({"CO-197"})))
    for cpt, dxs in policy.SUPPORTED_DX.items():
        dx_list = "; ".join(f"{d} ({policy.DIAGNOSES[d]})" for d in sorted(dxs))
        out.append(Passage(
            f"COV-{cpt}", f"Coverage guideline: CPT {cpt}",
            f"CPT {cpt} ({policy.PROCEDURES[cpt]['desc']}) is considered medically necessary when the record documents "
            f"one of the following diagnoses: {dx_list}. If the original claim listed an unsupported diagnosis because "
            "of a coding error, a corrected claim with the documented diagnosis may be submitted with the appeal.",
            None, cpt, frozenset({"CO-11", "CO-50"})))
    for code, meaning in policy.CARC.items():
        out.append(Passage(
            f"CARC-{code}", f"Reason code {code}",
            f"Claim adjustment reason code {code}: {meaning}", None, None, frozenset({code})))
    return out
