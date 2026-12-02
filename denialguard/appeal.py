"""RAG appeal assistant with a citation check.

1. Retrieve the payer's policy passages relevant to the claim and denial reason.
2. Draft an appeal letter with an LLM (OpenRouter), instructed to cite passages as [ID].
3. Validate: every cited ID must be one of the retrieved passages, and at least one
   citation is required. Invalid drafts are retried once, then replaced by a
   deterministic template letter built only from retrieved passages.
Every draft is returned for human review; nothing is sent automatically.
"""
from __future__ import annotations

import os
import re

import httpx

from . import policy
from .retrieval import PolicyRetriever

CITATION = re.compile(r"\[([A-Z]{2,5}-[A-Z0-9-]+)\]")

SYSTEM_PROMPT = (
    "You draft insurance claim appeal letters for a hospital billing team. Use ONLY the policy passages provided. "
    "Cite each policy you rely on with its ID in square brackets, e.g. [NWH-APL]. Never cite an ID that is not in the "
    "provided passages and never invent policy, codes or clinical facts. If the evidence provided does not support an "
    "appeal, say so plainly. Keep the letter under 250 words, formal, with no placeholders other than the signature."
)


def build_query(claim: dict, reason: str) -> str:
    cpt = claim["cpt"]
    return (f"{policy.CARC.get(reason, '')} {claim['payer']} CPT {cpt} {policy.PROCEDURES[cpt]['desc']} "
            f"diagnosis {claim['icd10']} appeal")


def validate_citations(letter: str, allowed_ids: set[str]) -> dict:
    cited = set(CITATION.findall(letter))
    invalid = sorted(cited - allowed_ids)
    return {"cited": sorted(cited), "invalid": invalid, "valid": bool(cited) and not invalid}


def evidence_lines(evidence: dict) -> list[str]:
    lines = []
    if evidence.get("retro_auth_number"):
        lines.append(f"Retrospective authorization {evidence['retro_auth_number']} has been approved.")
    if evidence.get("corrected_icd10"):
        dx = evidence["corrected_icd10"]
        lines.append(f"The documented diagnosis is {dx} ({policy.DIAGNOSES.get(dx, 'see record')}); "
                     "a corrected claim is enclosed.")
    if evidence.get("documentation_attached"):
        lines.append("The complete signed clinical documentation is enclosed.")
    if evidence.get("proof_of_timely_filing"):
        lines.append("Proof of timely original submission (clearinghouse acceptance report) is enclosed.")
    if evidence.get("notes"):
        lines.append(str(evidence["notes"]).strip())
    return lines


def template_letter(claim: dict, reason: str, passages, evidence: dict) -> str:
    cpt = claim["cpt"]
    cites = " ".join(f"[{p.id}]" for p, _ in passages[:3])
    facts = " ".join(evidence_lines(evidence)) or (
        "[REVIEWER: no supporting evidence was provided. Add it before sending, or do not appeal.]")
    return (
        f"To: {claim['payer']} Appeals Department\n"
        f"Re: First-level appeal, claim {claim.get('claim_id', '(claim ID)')}, CPT {cpt} "
        f"({policy.PROCEDURES[cpt]['desc']}), denial reason {reason}\n\n"
        f"We request reconsideration of the denial of this claim under reason code {reason} "
        f"({policy.CARC.get(reason, '').rstrip('.')}). {facts}\n\n"
        f"Under the applicable policies {cites}, the service meets the stated requirements, and this appeal is filed "
        "within the permitted appeal window. We ask that the claim be reprocessed for payment.\n\n"
        "Sincerely,\nBilling and Appeals Team"
    )


def call_llm(claim: dict, reason: str, passages, evidence: dict) -> str | None:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    context = "\n".join(f"[{p.id}] {p.title}: {p.text}" for p, _ in passages)
    user = (
        f"Claim: {claim.get('claim_id', 'N/A')}, payer {claim['payer']}, CPT {claim['cpt']} "
        f"({policy.PROCEDURES[claim['cpt']]['desc']}), diagnosis {claim['icd10']}.\n"
        f"Denial reason: {reason} ({policy.CARC.get(reason, '')}).\n"
        f"Evidence available: {' '.join(evidence_lines(evidence)) or 'none provided'}\n\n"
        f"Policy passages:\n{context}\n\nWrite the appeal letter."
    )
    try:
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": os.getenv("LLM_MODEL", "openrouter/free"), "temperature": 0.2,
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None


def draft_appeal(claim: dict, reason: str, evidence: dict | None = None,
                 retriever: PolicyRetriever | None = None, llm=call_llm) -> dict:
    evidence = evidence or {}
    if reason not in policy.CARC:
        raise ValueError(f"Unknown denial reason {reason}")
    retriever = retriever or PolicyRetriever()
    passages = retriever.search(build_query(claim, reason), payer=claim["payer"], cpt=claim["cpt"], reason=reason)
    allowed = {p.id for p, _ in passages}

    letter, generator, attempts = None, "template", []
    for _ in range(2):
        draft = llm(claim, reason, passages, evidence)
        if draft is None:
            break
        check = validate_citations(draft, allowed)
        attempts.append(check)
        if check["valid"]:
            letter, generator = draft, "llm"
            break
    if letter is None:
        letter = template_letter(claim, reason, passages, evidence)

    return {
        "letter": letter,
        "generator": generator,
        "citation_check": validate_citations(letter, allowed),
        "rejected_llm_drafts": sum(not a["valid"] for a in attempts),
        "retrieved": [{"id": p.id, "title": p.title, "text": p.text, "score": round(s, 3)} for p, s in passages],
        "evidence_provided": bool(evidence_lines(evidence)),
        "status": "draft_needs_human_review",
    }
