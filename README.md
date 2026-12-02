# DenialGuard — AI Claim Denial Prevention & Appeal Assistant

> 🚧 **Work in progress** (started December 2026). The denial-risk model, rule layer and tests work today; the RAG appeal assistant, API and dashboard are being built. See the roadmap below.

Healthcare providers lose significant revenue to claim denials, many of which are preventable: a missing prior authorization, a diagnosis that doesn't support the billed procedure, incomplete documentation or a missed filing deadline. DenialGuard checks a claim **before submission**, predicts its denial risk, explains *why*, and recommends what to fix. For claims that are still denied, it will draft an appeal that cites the relevant coverage policy.

It follows a **neuro-symbolic, human-in-the-loop** design:

1. **Symbolic payer-policy rules** catch explicit, known problems (prior auth, diagnosis–procedure mismatch, timely filing, documentation) and return actionable fixes.
2. **An ML model (XGBoost + SHAP)** scores denial risk and explains the drivers of each prediction, catching patterns the rules don't cover.
3. **Triage** combines both: fix before submitting, send to human review, or submit.
4. **RAG appeal assistant** *(in progress)* drafts appeal letters grounded in retrieved coverage-policy text and refuses to cite anything it did not retrieve.

> **All data is synthetic.** Procedure (CPT) and diagnosis (ICD-10-CM) codes and denial reason codes (CARC) are real code-system entries; payers, payer rules, patients and claims are fictional. Nothing here describes real patients or real payers.

## Current results (held-out test set, synthetic data)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| **XGBoost (DenialGuard)** | **0.936** | **0.834** |
| Logistic regression baseline | 0.731 | 0.493 |

20,000 synthetic claims, 21.4% denial rate, 75/25 stratified split. Reproduce with `python -m scripts.train` (writes `artifacts/metrics.json`).

Because the simulator knows the true reason for every denial, the explanations can be checked. Example SHAP output for denied test claims:

```
CLM009056  Bluepeak Insurance  CPT 29881  ICD-10 R05.9   true reason: CO-11 (diagnosis inconsistent with procedure)
           top drivers: icd10 (+2.68), cpt (+2.33)
CLM012627  Northwind Health    CPT 70553  ICD-10 G40.909 true reasons: CO-16, CO-29 (documentation, late filing)
           top drivers: days_to_submit (+2.52), documentation_score (+1.58)
```

## Project structure

```
denialguard/
  policy.py      CPT / ICD-10 / CARC tables, fictional payer rules
  simulator.py   synthetic claim generator with a known denial mechanism
  rules.py       symbolic payer-policy checks with actionable fixes
  model.py       XGBoost denial-risk model, SHAP explanations, triage
scripts/train.py generate data, train, evaluate against a baseline
tests/           pytest suite
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m scripts.train
```

## Roadmap

- [x] Synthetic claim simulator with real CPT / ICD-10 / CARC codes and known denial causes
- [x] Symbolic payer-policy rule layer with recommended fixes
- [x] XGBoost denial-risk model with SHAP explanations, compared with a baseline
- [x] Triage: fix before submit / human review / submit
- [ ] Check SHAP explanations against true denial reasons across the whole test set
- [ ] RAG appeal assistant: retrieve coverage-policy passages, draft appeal letters with citations
- [ ] FastAPI service (`/score`, `/explain`, `/appeal`) with PostgreSQL storage
- [ ] React dashboard: claim queue, risk and explanations, appeal drafts, human-review queue
- [ ] Docker, CI and deployment

## Licence

MIT
