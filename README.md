# DenialGuard — AI Claim Denial Prevention & Appeal Assistant

**Predict, explain and prevent healthcare claim denials before submission, and draft policy-grounded appeals for the ones that are still denied.**

**Live demo:** [huggingface.co/spaces/vedant2407/denialguard](https://huggingface.co/spaces/vedant2407/denialguard) (free tier: it may take a few seconds to wake up)

![Pre-submission queue](docs/screenshots/queue.png)

Hospitals lose significant revenue to claim denials, and many are preventable: a missing prior authorization, a diagnosis that doesn't support the billed procedure, incomplete documentation or a missed filing deadline. DenialGuard checks every claim **before it is submitted**, scores its denial risk, explains *why*, recommends the fix, and drafts an appeal that cites the payer's own policy when a denial does happen.

> **All data is synthetic.** Procedure (CPT), diagnosis (ICD-10-CM) and denial reason (CARC) codes are real code-system entries. Payers, payer rules, policy text, patients and claims are fictional. Nothing here describes real patients or real payers.

## How it works

DenialGuard uses a **neuro-symbolic, human-in-the-loop** design:

| Layer | What it does | Code |
|---|---|---|
| **Symbolic policy rules** | Catches explicit payer-rule problems (prior auth, diagnosis–procedure mismatch, timely filing, documentation) and returns an actionable fix | `rules.py` |
| **ML risk model** | XGBoost scores denial risk; SHAP explains each prediction, catching patterns the rules don't cover | `model.py` |
| **Triage** | Combines both: *fix before submit*, *human review (high risk / uncertain)* or *submit* | `model.py` |
| **RAG appeal assistant** | Retrieves the payer's relevant policy passages and drafts an appeal that must cite them. Drafts with invented citations are rejected | `retrieval.py`, `appeal.py` |
| **Human review + audit trail** | Every score and appeal draft is logged to SQLite. Reviewers approve, edit or reject drafts; edited letters are re-checked so a human edit can't add an unretrieved citation | `audit.py` |
| **API + dashboard** | FastAPI service and a React dashboard with a pre-submission queue, CSV batch upload, claim checker and appeal review | `api.py`, `frontend/` |

```
claim ──► policy rules ──┐
      └─► XGBoost risk ──┼─► triage ──► fix / human review / submit
          + SHAP drivers ┘
denied claim ──► retrieve payer policy (metadata filter + TF-IDF) ──► LLM draft ──► citation check ──► human review ──► audit log
                                                                         └─ invalid twice ─► safe template letter   (approve / edit / reject)
```

## Results (held-out, synthetic data)

Reproduce with `python -m scripts.train` and `python -m scripts.eval_retrieval` (both write `artifacts/metrics.json`).

| Denial-risk model | ROC-AUC | PR-AUC |
|---|---|---|
| **XGBoost (DenialGuard)** | **0.936** | **0.834** |
| Logistic regression baseline | 0.731 | 0.493 |

20,000 synthetic claims, 21.4% denial rate, 75/25 stratified split. Brier score 0.064.

**Does triage actually prevent denials?** Applying the triage policy (rules + risk thresholds 0.2 / 0.6) to the 5,000 held-out claims:

| Triage action | Share of claims | Denial rate in group | Share of all denials |
|---|---|---|---|
| Fix before submit (rule hit) | 22.5% | 82.1% | 86.5% |
| Human review (uncertain, 0.2–0.6) | 3.2% | 37.1% | 5.5% |
| Human review (high risk, no rule hit) | 0.04% | 0.0% | 0.0% |
| Submit | 74.2% | 2.3% | 8.0% |

Holding back **25.8%** of claims intercepts **92.1%** of the denials before submission, and the denial rate of the claims that do go out drops from **21.4% to 2.3%**. The review band matters: it catches medical-necessity (CO-50) denials that no explicit rule flags.

**Are the explanations right?** Real denial data rarely lets you check this. Here the simulator records the true reason for every denial, so the explanations can be tested on all 1,069 denied test claims:

| Explanation check | Result |
|---|---|
| SHAP's top driver is a true cause of the denial | **89.4%** |
| Every true cause appears among the top-3 SHAP drivers | **92.2%** |

About 2% of simulated denials are deliberately random ("unexplained"), so 100% is not reachable.

**Retrieval:** across all 215 payer × procedure × denial-reason combinations, the passage an appeal must rely on is in the top 4 retrieved **100%** of the time, and **no other payer's policy is ever returned**. The corpus is small and structured (45 passages), so this mainly checks that filtering and ranking behave correctly.

## Appeal drafting safeguards

- Retrieval only returns the **claim's own payer's** policies plus general coverage guidelines.
- The LLM must cite passages as `[ID]`. Every cited ID must be among the retrieved passages, and at least one citation is required.
- An invalid draft is retried once; if it fails again, a deterministic template letter built only from retrieved passages is used.
- If no supporting evidence is provided, the letter says so and asks the reviewer to add it. The system never invents evidence.
- Every draft is returned with status `draft_needs_human_review` and an `appeal_id`. Nothing is sent automatically.
- A reviewer then approves, edits or rejects it (`POST /api/appeals/{id}/review`). Approval is refused if the draft failed the citation check or still contains a `[REVIEWER: …]` placeholder; an edited letter must still cite only the passages retrieved for that claim.
- Every decision is stored with reviewer name and timestamp in an SQLite audit trail (`$DENIALGUARD_DB`, default `artifacts/audit.db`).

The LLM step is optional: set `OPENROUTER_API_KEY` to enable it. Without a key, the safe template is used.

| Check a new claim | Policy-grounded appeal |
|---|---|
| ![New claim](docs/screenshots/new-claim.png) | ![Appeal](docs/screenshots/appeal.png) |

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/meta` | Payers, procedures, diagnoses, reason codes |
| GET | `/api/metrics` | Model, explanation and retrieval metrics |
| GET | `/api/claims/queue` | 40 unseen synthetic claims, scored and triaged |
| GET | `/api/claims/sample.csv` | Example CSV for batch upload |
| POST | `/api/score` | Risk, triage action, rule hits and SHAP drivers for one claim |
| POST | `/api/score/batch` | Score up to 500 claims in one call (dashboard CSV upload) |
| POST | `/api/appeal` | RAG appeal draft with citation check, retrieved passages and `appeal_id` |
| POST | `/api/appeals/{id}/review` | Reviewer decision: `approved`, `edited` (re-validated) or `rejected` |
| GET | `/api/appeals` | Appeal drafts and their review status |
| GET | `/api/audit` | Scoring decisions and review summary |
| GET | `/api/policies/search` | Search the policy corpus |

Interactive docs at `/docs` when the server is running.

## Run locally

```bash
# Backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.train
python -m scripts.eval_retrieval
python -m pytest -q
ruff check .
uvicorn denialguard.api:app --reload --port 8000

# Frontend (second terminal)
cd frontend
npm install
npm run dev                       # http://localhost:5173 (proxies /api to :8000)
```

To serve everything from one server, run `npm run build` in `frontend/`; FastAPI then serves the dashboard at http://localhost:8000.

**Docker:** `docker build -t denialguard . && docker run -p 7860:7860 denialguard`. The image builds the dashboard, trains the model and serves on port 7860.

## Deploy to Hugging Face Spaces

`.github/workflows/deploy-hf.yml` deploys every push to `main` to a free Docker Space (it creates the Space on the first run). One-time setup:

1. Create a Hugging Face access token with **write** permission (huggingface.co → Settings → Access Tokens).
2. In this GitHub repo, go to **Settings → Secrets and variables → Actions** and add:
   - secret `HF_TOKEN`: the token
   - variable `HF_SPACE`: `<your-hf-username>/denialguard`
3. Push to `main`, or run the workflow from the **Actions** tab. The first build takes a few minutes (it trains the model inside the image).

Optional: add `OPENROUTER_API_KEY` as a secret in the Space's settings to enable LLM-written appeal drafts. Free Spaces sleep after a period of inactivity and wake on the next visit. The audit trail lives on the Space's disk and resets when the Space restarts.

## Project structure

```
denialguard/
  policy.py         CPT / ICD-10 / CARC tables and fictional payer rules
  simulator.py      synthetic claim generator with a known denial mechanism
  rules.py          symbolic payer-policy checks with fixes
  model.py          XGBoost model, SHAP explanations, triage
  validation.py     checks SHAP explanations against true denial causes
  corpus.py         policy passages generated from the payer rules
  retrieval.py      metadata-filtered TF-IDF retrieval
  appeal.py         RAG appeal drafting with citation check and safe fallback
  service.py        model loading and scoring helpers
  audit.py          SQLite audit trail and reviewer decisions
  api.py            FastAPI app (also serves the built dashboard)
scripts/            train.py, eval_retrieval.py
frontend/           React + TypeScript dashboard (Vite)
tests/              pytest suite (30 tests)
```

## Limitations

- All data is synthetic, and the denial mechanism is simpler than real payer behaviour. The metrics show the pipeline works as designed, not how it would perform on real claims.
- The policy corpus is small and generated from the same rules as the simulator. Real policy documents are long, inconsistent and change often.
- TF-IDF retrieval is enough for this corpus; a real system would need semantic embeddings and document chunking.
- The audit trail uses SQLite and has no authentication: the reviewer name is self-reported. A real deployment needs user accounts and a shared database.

## Roadmap

- [ ] Semantic embedding retrieval over longer, unstructured policy documents
- [x] Reviewer approve / edit / reject with an audit trail (SQLite)
- [x] Batch scoring and CSV upload
- [ ] Use approved and edited appeals as few-shot examples for future drafts
- [ ] Move the audit trail to PostgreSQL with reviewer authentication
- [ ] Payment-variance (underpayment) anomaly detection

## Licence

MIT
