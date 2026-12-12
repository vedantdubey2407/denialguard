import csv
import io

from fastapi.testclient import TestClient

from denialguard.api import app

client = TestClient(app)
CLAIM = {"claim_id": "T2", "payer": "Northwind Health", "cpt": "70553", "icd10": "G43.909",
         "specialty": "Radiology", "place_of_service": "22", "patient_age": 54, "billed_amount": 2600,
         "prior_auth_on_file": 0, "documentation_score": 0.9, "days_to_submit": 12}


def draft():
    r = client.post("/api/appeal", json={"claim": CLAIM, "reason": "CO-197",
                                         "evidence": {"retro_auth_number": "RA-7"}})
    assert r.status_code == 200
    return r.json()


def test_batch_matches_single_scores():
    other = {**CLAIM, "claim_id": "T3", "prior_auth_on_file": 1, "cpt": "99214", "icd10": "I10",
             "specialty": "Primary Care", "billed_amount": 180}
    batch = client.post("/api/score/batch", json={"claims": [CLAIM, other]}).json()
    single = [client.post("/api/score", json=c).json() for c in (CLAIM, other)]
    assert [b["risk"] for b in batch] == [s["risk"] for s in single]
    assert batch[0]["claim"]["claim_id"] == "T2"


def test_batch_limits():
    assert client.post("/api/score/batch", json={"claims": []}).status_code == 422
    assert client.post("/api/score/batch", json={"claims": [CLAIM] * 501}).status_code == 422


def test_sample_csv_round_trips_through_batch():
    text = client.get("/api/claims/sample.csv").text
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 25 and "denied" not in rows[0]
    num = {"patient_age": int, "billed_amount": float, "prior_auth_on_file": int,
           "documentation_score": float, "days_to_submit": int}
    claims = [{k: num[k](v) if k in num else v for k, v in r.items()} for r in rows]
    assert client.post("/api/score/batch", json={"claims": claims}).status_code == 200


def test_scores_are_audited():
    client.post("/api/score", json={**CLAIM, "claim_id": "AUDIT-1"})
    log = client.get("/api/audit").json()
    assert any(e["claim_id"] == "AUDIT-1" for e in log["recent_scores"])
    assert log["summary"]["scored_by_action"]


def test_approve_appeal():
    a = draft()
    r = client.post(f"/api/appeals/{a['appeal_id']}/review", json={"decision": "approved", "reviewer": "qa"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert r.json()["final_letter"] == a["letter"]
    again = client.post(f"/api/appeals/{a['appeal_id']}/review", json={"decision": "rejected", "reviewer": "qa"})
    assert again.status_code == 409


def test_edited_letter_must_keep_valid_citations():
    a = draft()
    url = f"/api/appeals/{a['appeal_id']}/review"
    bad = client.post(url, json={"decision": "edited", "reviewer": "qa", "final_letter": "Pay per [FAKE-1]."})
    assert bad.status_code == 422
    none = client.post(url, json={"decision": "edited", "reviewer": "qa", "final_letter": "Please pay."})
    assert none.status_code == 422
    good_id = a["retrieved"][0]["id"]
    ok = client.post(url, json={"decision": "edited", "reviewer": "qa", "final_letter": f"Pay per [{good_id}]."})
    assert ok.status_code == 200 and ok.json()["status"] == "edited"


def test_review_unknown_appeal():
    r = client.post("/api/appeals/nope/review", json={"decision": "rejected", "reviewer": "qa"})
    assert r.status_code == 404


def test_appeals_listing():
    a = draft()
    assert any(x["id"] == a["appeal_id"] for x in client.get("/api/appeals").json())


def test_letter_with_reviewer_placeholder_cannot_be_approved():
    r = client.post("/api/appeal", json={"claim": CLAIM, "reason": "CO-197"})   # no evidence
    a = r.json()
    assert "[REVIEWER:" in a["letter"]
    url = f"/api/appeals/{a['appeal_id']}/review"
    assert client.post(url, json={"decision": "approved", "reviewer": "qa"}).status_code == 422
    letter = a["letter"]
    start = letter.index("[REVIEWER:")
    end = letter.index("]", start) + 1
    fixed = letter[:start] + "Retrospective authorization RA-5 has been approved." + letter[end:]
    assert client.post(url, json={"decision": "edited", "reviewer": "qa", "final_letter": fixed}).status_code == 200
