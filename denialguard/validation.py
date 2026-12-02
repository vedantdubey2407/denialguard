"""Check SHAP explanations against the simulator's known denial causes.

Real denial data rarely says *why* a model's explanation is right. Here every
denied claim carries the true CARC reason(s), so we can measure whether the
features SHAP blames are the ones that actually caused the denial.
"""
from __future__ import annotations

# Features that legitimately explain each denial reason.
REASON_FEATURES: dict[str, set[str]] = {
    "CO-197": {"prior_auth_on_file", "cpt", "payer"},       # missing prior authorization
    "CO-11": {"icd10", "cpt"},                              # diagnosis does not support procedure
    "CO-16": {"documentation_score"},                       # incomplete documentation
    "CO-29": {"days_to_submit", "payer"},                   # late filing (limit varies by payer)
    "CO-50": {"icd10", "documentation_score", "cpt"},       # medical necessity
}


def explanation_matches(reasons: list[str], drivers: list[tuple[str, float]]) -> dict[str, bool]:
    """drivers: SHAP (feature, contribution) pairs sorted by |contribution|, descending."""
    pushing_up = [f for f, v in drivers if v > 0]
    expected = set().union(*(REASON_FEATURES[r] for r in reasons)) if reasons else set()
    top1 = bool(pushing_up) and pushing_up[0] in expected
    all_covered = all(REASON_FEATURES[r] & set(pushing_up[:3]) for r in reasons) if reasons else False
    return {"top1_match": top1, "all_reasons_in_top3": all_covered}


def summarize(rows: list[dict[str, bool]]) -> dict[str, float]:
    n = len(rows)
    return {
        "n_denied_claims": n,
        "top1_driver_matches_true_cause": round(sum(r["top1_match"] for r in rows) / n, 4) if n else 0.0,
        "all_true_causes_in_top3_drivers": round(sum(r["all_reasons_in_top3"] for r in rows) / n, 4) if n else 0.0,
    }
