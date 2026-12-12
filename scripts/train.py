"""Generate synthetic claims, train the denial-risk model and report held-out metrics.

Usage: python -m scripts.train
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from denialguard.model import ACTIONS, explain, prepare, train, triage
from denialguard.simulator import generate_claims
from denialguard.validation import explanation_matches, summarize

ROOT = Path(__file__).resolve().parents[1]


def evaluate_triage(test_df: pd.DataFrame, risk) -> dict:
    """What the triage policy does on held-out claims: workload per action and how many
    of the eventual denials each action intercepts before submission."""
    actions = [triage(c, float(r))["action"] for c, r in zip(test_df.to_dict("records"), risk, strict=True)]
    t = pd.DataFrame({"action": actions, "denied": test_df["denied"].to_numpy()})
    n, n_denied = len(t), int(t["denied"].sum())
    per_action = {}
    for a in ACTIONS:
        sub = t[t["action"] == a]
        per_action[a] = {
            "share_of_claims": round(len(sub) / n, 4),
            "denial_rate": round(float(sub["denied"].mean()), 4) if len(sub) else 0.0,
            "share_of_denials": round(int(sub["denied"].sum()) / n_denied, 4),
        }
    stopped = t["action"] != "submit"
    return {
        "per_action": per_action,
        "denials_intercepted": round(int(t.loc[stopped, "denied"].sum()) / n_denied, 4),
        "claims_held_back": round(float(stopped.mean()), 4),
        "denial_rate_if_submitted_as_is": round(float(t["denied"].mean()), 4),
        "denial_rate_of_submitted_claims": round(float(t.loc[~stopped, "denied"].mean()), 4),
    }


def main() -> None:
    df = generate_claims(n=20_000, seed=0)
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "synthetic_claims.csv", index=False)

    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df["denied"])
    model = train(train_df)
    p = model.predict_proba(prepare(test_df))[:, 1]

    # Baseline: logistic regression on numeric + one-hot categorical features.
    Xtr = pd.get_dummies(train_df[[c for c in prepare(train_df).columns]], dtype=float)
    Xte = pd.get_dummies(test_df[[c for c in prepare(test_df).columns]], dtype=float).reindex(columns=Xtr.columns, fill_value=0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, train_df["denied"])
    p_lr = lr.predict_proba(Xte)[:, 1]

    metrics = {
        "n_claims": len(df),
        "denial_rate": round(float(df["denied"].mean()), 4),
        "xgboost": {"roc_auc": round(roc_auc_score(test_df["denied"], p), 4),
                    "pr_auc": round(average_precision_score(test_df["denied"], p), 4)},
        "logistic_regression_baseline": {"roc_auc": round(roc_auc_score(test_df["denied"], p_lr), 4),
                                         "pr_auc": round(average_precision_score(test_df["denied"], p_lr), 4)},
        "note": "Synthetic data with a known denial mechanism; not real claims.",
    }
    metrics["xgboost"]["brier"] = round(brier_score_loss(test_df["denied"], p), 4)
    metrics["triage"] = evaluate_triage(test_df, p)

    # Explanation validation on every denied test claim.
    denied = test_df[test_df["denied"] == 1]
    checks = [explanation_matches(r.split("|"), d)
              for r, d in zip(denied["denial_reasons"], explain(model, denied, top_k=len(prepare(denied).columns)), strict=True)]
    metrics["explanation_validation"] = summarize(checks)

    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    model.save_model(ROOT / "artifacts" / "denial_model.json")
    print(json.dumps(metrics, indent=2))

    sample = test_df[test_df["denied"] == 1].head(3)
    for (_, row), drivers in zip(sample.iterrows(), explain(model, sample), strict=True):
        print(row["claim_id"], row["payer"], row["cpt"], row["icd10"], "true reasons:", row["denial_reasons"])
        print("   top SHAP drivers:", [(f, round(v, 2)) for f, v in drivers])


if __name__ == "__main__":
    main()
