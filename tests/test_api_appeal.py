from fastapi.testclient import TestClient

from denialguard.api import app
from denialguard.appeal import draft_appeal, validate_citations
from denialguard.retrieval import PolicyRetriever
from denialguard.validation import explanation_matches

client = TestClient(app)
CLAIM = {"claim_id": "T1", "payer": "Northwind Health", "cpt": "70553", "icd10": "G43.909",
         "specialty": "Radiology", "place_of_service": "22", "patient_age": 54, "billed_amount": 2600,
         "prior_auth_on_file": 0, "documentation_score": 0.9, "days_to_submit": 12}
RETRIEVER = PolicyRetriever()


def test_health_and_meta():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Northwind Health" in client.get("/api/meta").json()["payers"]


def test_score_missing_prior_auth_is_flagged():
    r = client.post("/api/score", json=CLAIM).json()
    assert r["action"] == "fix_before_submit"
    assert [h["carc"] for h in r["rule_hits"]] == ["CO-197"]
    assert 0 <= r["risk"] <= 1 and len(r["drivers"]) == 4


def test_score_rejects_unknown_codes():
    assert client.post("/api/score", json={**CLAIM, "cpt": "00000"}).status_code == 422


def test_queue_returns_scored_claims():
    q = client.get("/api/claims/queue").json()
    assert len(q) == 40 and {"claim", "risk", "action", "drivers"} <= set(q[0])


def test_retrieval_respects_payer():
    hits = RETRIEVER.search("prior authorization MRI", payer="Bluepeak Insurance", cpt="70553", reason="CO-197")
    assert all(p.payer in (None, "Bluepeak Insurance") for p, _ in hits)
    assert hits[0][0].id == "BPI-PA-70553"


def test_appeal_template_cites_only_retrieved_passages():
    out = draft_appeal(CLAIM, "CO-197", {"retro_auth_number": "RA-1"}, retriever=RETRIEVER, llm=lambda *a: None)
    assert out["generator"] == "template" and out["citation_check"]["valid"]
    assert "NWH-PA-70553" in out["citation_check"]["cited"]


def test_hallucinated_citation_is_rejected():
    out = draft_appeal(CLAIM, "CO-197", {}, retriever=RETRIEVER, llm=lambda *a: "Pay per [FAKE-POLICY-1].")
    assert out["generator"] == "template" and out["rejected_llm_drafts"] == 2
    assert not out["evidence_provided"] and "REVIEWER" in out["letter"]


def test_valid_llm_draft_is_kept():
    out = draft_appeal(CLAIM, "CO-197", {}, retriever=RETRIEVER,
                       llm=lambda *a: "Retro auth approved per [NWH-PA-70553].")
    assert out["generator"] == "llm"


def test_citation_validator():
    assert validate_citations("see [NWH-APL]", {"NWH-APL"})["valid"]
    assert not validate_citations("no citations", {"NWH-APL"})["valid"]


def test_appeal_endpoint():
    r = client.post("/api/appeal", json={"claim": CLAIM, "reason": "CO-197",
                                         "evidence": {"retro_auth_number": "RA-9"}})
    assert r.status_code == 200 and r.json()["status"] == "draft_needs_human_review"


def test_explanation_matching():
    assert explanation_matches(["CO-11"], [("icd10", 2.0), ("cpt", 1.0)])["top1_match"]
    assert not explanation_matches(["CO-29"], [("icd10", 2.0), ("cpt", 1.0)])["top1_match"]
