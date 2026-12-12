"""Denial-risk model (XGBoost) with SHAP explanations and a triage decision."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from . import policy
from .rules import check_claim

CATEGORICAL = ["payer", "cpt", "icd10", "specialty", "place_of_service"]
NUMERIC = ["patient_age", "billed_amount", "prior_auth_on_file", "documentation_score", "days_to_submit"]
FEATURES = CATEGORICAL + NUMERIC

# Fixed vocabularies, so a category gets the same integer code whether the frame
# holds one claim or twenty thousand. With per-batch `astype("category")` the codes
# depend on which values happen to be present, which silently corrupts single-claim
# scoring on XGBoost versions that don't store category mappings in the model.
VOCAB: dict[str, list[str]] = {
    "payer": sorted(policy.PAYERS),
    "cpt": sorted(policy.PROCEDURES),
    "icd10": sorted(policy.DIAGNOSES),
    "specialty": sorted(policy.SPECIALTIES),
    "place_of_service": sorted(policy.PLACES_OF_SERVICE),
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=VOCAB[c])
    for c in NUMERIC:
        X[c] = X[c].astype(float)
    return X


def train(df: pd.DataFrame, seed: int = 0) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        enable_categorical=True, tree_method="hist", eval_metric="logloss", random_state=seed,
    )
    model.fit(prepare(df), df["denied"])
    return model


def explain(model: XGBClassifier, df: pd.DataFrame, top_k: int = 3) -> list[list[tuple[str, float]]]:
    """Top SHAP drivers (feature, contribution in log-odds) for each claim."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(prepare(df))
    out = []
    for row in np.asarray(values):
        idx = np.argsort(-np.abs(row))[:top_k]
        out.append([(FEATURES[i], float(row[i])) for i in idx])
    return out


ACTIONS = ["fix_before_submit", "human_review_high_risk", "human_review_uncertain", "submit"]


def triage(claim: dict, risk: float, low: float = 0.2, high: float = 0.6) -> dict:
    """Combine symbolic rules with ML risk into one recommended action.

    - Any rule hit -> fix before submitting (deterministic, explainable).
    - High ML risk with no rule hit -> human review (pattern the rules don't cover).
    - Uncertain band -> human review queue.
    - Low risk -> submit.
    """
    hits = check_claim(claim)
    if hits:
        action = "fix_before_submit"
    elif risk >= high:
        action = "human_review_high_risk"
    elif risk > low:
        action = "human_review_uncertain"
    else:
        action = "submit"
    return {"risk": round(float(risk), 3), "action": action,
            "rule_hits": [h.__dict__ for h in hits]}
