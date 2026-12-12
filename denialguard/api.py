"""FastAPI service. Run: uvicorn denialguard.api:app --reload"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import audit, policy
from .appeal import draft_appeal
from .service import get_metrics, get_model, get_retriever, sample_csv, sample_queue, score_claims

MAX_BATCH = 500

@asynccontextmanager
async def lifespan(_: FastAPI):
    get_model()          # load or train once at startup
    get_retriever()
    yield


app = FastAPI(title="DenialGuard API", version="0.3.0", lifespan=lifespan,
              description="Claim denial risk scoring, explanations, triage and RAG appeal drafting. Synthetic data only.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Claim(BaseModel):
    claim_id: str = "NEW-CLAIM"
    payer: str
    cpt: str
    icd10: str
    specialty: str = "Primary Care"
    place_of_service: Literal["11", "22", "24"] = "11"
    patient_age: int = Field(50, ge=0, le=120)
    billed_amount: float = Field(..., gt=0)
    prior_auth_on_file: int = Field(0, ge=0, le=1)
    documentation_score: float = Field(0.9, ge=0, le=1)
    days_to_submit: int = Field(10, ge=0)

    @field_validator("payer")
    @classmethod
    def known_payer(cls, v):
        if v not in policy.PAYERS:
            raise ValueError(f"unknown payer; expected one of {sorted(policy.PAYERS)}")
        return v

    @field_validator("cpt")
    @classmethod
    def known_cpt(cls, v):
        if v not in policy.PROCEDURES:
            raise ValueError("unknown CPT code for this demo")
        return v

    @field_validator("icd10")
    @classmethod
    def known_dx(cls, v):
        if v not in policy.DIAGNOSES:
            raise ValueError("unknown ICD-10 code for this demo")
        return v

    @field_validator("specialty")
    @classmethod
    def known_specialty(cls, v):
        if v not in policy.SPECIALTIES:
            raise ValueError(f"unknown specialty; expected one of {policy.SPECIALTIES}")
        return v


class Evidence(BaseModel):
    retro_auth_number: str | None = None
    corrected_icd10: str | None = None
    documentation_attached: bool = False
    proof_of_timely_filing: bool = False
    notes: str | None = Field(None, max_length=1000)


class AppealRequest(BaseModel):
    claim: Claim
    reason: str
    evidence: Evidence = Evidence()


class BatchRequest(BaseModel):
    claims: list[Claim] = Field(..., min_length=1, max_length=MAX_BATCH)


class Review(BaseModel):
    decision: Literal["approved", "edited", "rejected"]
    reviewer: str = Field(..., min_length=1, max_length=80)
    final_letter: str | None = Field(None, max_length=6000)
    note: str | None = Field(None, max_length=1000)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return {
        "payers": {k: {"prior_auth": sorted(v["prior_auth"]), "timely_filing_days": v["timely_filing_days"]}
                   for k, v in policy.PAYERS.items()},
        "procedures": policy.PROCEDURES, "diagnoses": policy.DIAGNOSES, "carc": policy.CARC,
        "specialties": policy.SPECIALTIES, "places_of_service": policy.PLACES_OF_SERVICE,
    }


@app.get("/api/metrics")
def metrics():
    return get_metrics()


@app.get("/api/claims/queue")
def queue():
    return sample_queue()


@app.get("/api/claims/sample.csv", response_class=PlainTextResponse)
def claims_sample_csv():
    """Example CSV for the batch upload (fresh synthetic claims, no outcomes)."""
    return PlainTextResponse(sample_csv(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=sample_claims.csv"})


@app.post("/api/score")
def score(claim: Claim):
    c = claim.model_dump()
    result = score_claims([c])[0]
    audit.log_scores([c], [result])
    return result


@app.post("/api/score/batch")
def score_batch(req: BatchRequest):
    """Score up to 500 claims in one call (used by the dashboard's CSV upload)."""
    claims = [c.model_dump() for c in req.claims]
    results = score_claims(claims)
    audit.log_scores(claims, results)
    return [{"claim": c, **r} for c, r in zip(claims, results, strict=True)]


@app.post("/api/appeal")
def appeal(req: AppealRequest):
    if req.reason not in policy.CARC:
        raise HTTPException(422, f"unknown denial reason; expected one of {sorted(policy.CARC)}")
    claim = req.claim.model_dump()
    result = draft_appeal(claim, req.reason, req.evidence.model_dump(), retriever=get_retriever())
    result["appeal_id"] = audit.record_appeal(claim, req.reason, result)
    return result


@app.get("/api/appeals")
def appeals(limit: int = Query(50, ge=1, le=500)):
    return audit.list_appeals(limit)


@app.post("/api/appeals/{appeal_id}/review")
def review(appeal_id: str, body: Review):
    """Human-in-the-loop decision. Edited letters are re-checked against the retrieved passages."""
    try:
        return audit.review_appeal(appeal_id, body.decision, body.reviewer, body.final_letter, body.note)
    except KeyError:
        raise HTTPException(404, "appeal not found") from None
    except audit.ReviewError as e:
        raise HTTPException(409 if "already reviewed" in str(e) else 422, str(e)) from e


@app.get("/api/audit")
def audit_log(limit: int = Query(50, ge=1, le=500)):
    return {"summary": audit.summary(), "recent_scores": audit.recent_scores(limit)}


@app.get("/api/policies/search")
def search_policies(q: str = Query(..., min_length=2), payer: str | None = None, cpt: str | None = None,
                    reason: str | None = None, k: int = Query(5, ge=1, le=20)):
    hits = get_retriever().search(q, payer=payer, cpt=cpt, reason=reason, k=k)
    return [{"id": p.id, "title": p.title, "text": p.text, "score": round(s, 3)} for p, s in hits]


# Serve the built React dashboard (frontend/dist) when present.
DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "not found")
        return FileResponse(DIST / "index.html")
