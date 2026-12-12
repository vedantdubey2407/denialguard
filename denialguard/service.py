"""Loads (or trains) the model once and exposes scoring helpers used by the API."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from .model import explain, prepare, train, triage
from .retrieval import PolicyRetriever
from .simulator import generate_claims

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "denial_model.json"


@lru_cache(maxsize=1)
def get_model() -> XGBClassifier:
    if MODEL_PATH.exists():
        model = XGBClassifier(enable_categorical=True)
        model.load_model(MODEL_PATH)
        return model
    model = train(generate_claims(n=20_000, seed=0))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)
    return model


@lru_cache(maxsize=1)
def get_retriever() -> PolicyRetriever:
    return PolicyRetriever()


@lru_cache(maxsize=1)
def get_metrics() -> dict:
    path = ROOT / "artifacts" / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


def score_claims(claims: list[dict]) -> list[dict]:
    model = get_model()
    df = pd.DataFrame(claims)
    risks = model.predict_proba(prepare(df))[:, 1]
    drivers = explain(model, df, top_k=4)
    out = []
    for claim, risk, d in zip(claims, risks, drivers, strict=True):
        result = triage(claim, float(risk))
        result["drivers"] = [{"feature": f, "contribution": round(v, 3)} for f, v in d]
        out.append(result)
    return out


@lru_cache(maxsize=1)
def sample_queue(n: int = 40, seed: int = 7) -> list[dict]:
    """A fresh batch of unseen synthetic claims (different seed from training) for the dashboard."""
    df = generate_claims(n=n, seed=seed)
    claims = df.drop(columns=["denied", "denial_reasons"]).to_dict(orient="records")
    scored = score_claims(claims)
    return [{"claim": c, **s, "simulated_outcome": {"denied": int(d), "reasons": r.split("|") if r else []}}
            for c, s, d, r in zip(claims, scored, df["denied"], df["denial_reasons"], strict=True)]


def sample_csv(n: int = 25, seed: int = 21) -> str:
    """Fresh synthetic claims without outcomes, in the column layout the batch upload expects."""
    df = generate_claims(n=n, seed=seed).drop(columns=["denied", "denial_reasons"])
    df["claim_id"] = [f"UPL{i:04d}" for i in range(n)]
    return df.to_csv(index=False)
