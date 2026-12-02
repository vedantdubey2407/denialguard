"""Retrieval check: for every payer x procedure x denial reason, is the passage an
appeal must rely on among the top-4 retrieved? Usage: python -m scripts.eval_retrieval"""
from __future__ import annotations

import json
from pathlib import Path

from denialguard import policy
from denialguard.appeal import build_query
from denialguard.corpus import PAYER_CODE
from denialguard.retrieval import PolicyRetriever

ROOT = Path(__file__).resolve().parents[1]


def expected_id(payer: str, cpt: str, reason: str) -> str | None:
    code = PAYER_CODE[payer]
    if reason == "CO-197":
        return f"{code}-PA-{cpt}" if cpt in policy.PAYERS[payer]["prior_auth"] else None
    return {"CO-11": f"COV-{cpt}", "CO-50": f"COV-{cpt}", "CO-29": f"{code}-TF", "CO-16": f"{code}-DOC"}[reason]


def main() -> None:
    r = PolicyRetriever()
    hits = total = leaks = 0
    for payer in policy.PAYERS:
        for cpt in policy.PROCEDURES:
            for reason in policy.CARC:
                exp = expected_id(payer, cpt, reason)
                if exp is None:
                    continue
                claim = {"payer": payer, "cpt": cpt, "icd10": sorted(policy.SUPPORTED_DX[cpt])[0]}
                got = r.search(build_query(claim, reason), payer=payer, cpt=cpt, reason=reason, k=4)
                ids = [p.id for p, _ in got]
                total += 1
                hits += exp in ids
                leaks += any(p.payer not in (None, payer) for p, _ in got)
    result = {"queries": total, "hit_at_4": round(hits / total, 4), "other_payer_passages_returned": leaks}
    path = ROOT / "artifacts" / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics["retrieval"] = result
    path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
