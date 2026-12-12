"""Audit trail and reviewer decisions (SQLite, standard library only).

Every scoring decision and appeal draft is recorded. Appeal drafts start as
`draft_needs_human_review`; a reviewer then approves, edits or rejects them.
An edited letter must still pass the citation check against the passages that
were retrieved for the original draft, so a human edit cannot introduce a
policy citation the system never retrieved.

Database path: $DENIALGUARD_DB, default artifacts/audit.db.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .appeal import validate_citations

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = {"approved", "edited", "rejected"}
PLACEHOLDER = "[REVIEWER:"

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_conn_path: str | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS score_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    claim_id TEXT,
    payer TEXT,
    cpt TEXT,
    risk REAL,
    action TEXT,
    rule_hits TEXT,
    claim TEXT
);
CREATE TABLE IF NOT EXISTS appeals (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    claim_id TEXT,
    payer TEXT,
    reason TEXT,
    generator TEXT,
    letter TEXT,
    citation_valid INTEGER,
    retrieved_ids TEXT,
    status TEXT NOT NULL,
    reviewer TEXT,
    final_letter TEXT,
    review_note TEXT,
    reviewed_ts TEXT
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _db() -> sqlite3.Connection:
    global _conn, _conn_path
    path = os.getenv("DENIALGUARD_DB", str(ROOT / "artifacts" / "audit.db"))
    if _conn is None or _conn_path != path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.executescript(SCHEMA)
        _conn_path = path
    return _conn


def log_scores(claims: list[dict], results: list[dict]) -> None:
    rows = [(_now(), c.get("claim_id"), c.get("payer"), c.get("cpt"), r["risk"], r["action"],
             json.dumps([h["carc"] for h in r["rule_hits"]]), json.dumps(c))
            for c, r in zip(claims, results, strict=True)]
    with _lock:
        db = _db()
        db.executemany("INSERT INTO score_events (ts, claim_id, payer, cpt, risk, action, rule_hits, claim) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        db.commit()


def record_appeal(claim: dict, reason: str, result: dict) -> str:
    appeal_id = uuid.uuid4().hex[:12]
    with _lock:
        db = _db()
        db.execute(
            "INSERT INTO appeals (id, ts, claim_id, payer, reason, generator, letter, citation_valid, "
            "retrieved_ids, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (appeal_id, _now(), claim.get("claim_id"), claim["payer"], reason, result["generator"],
             result["letter"], int(result["citation_check"]["valid"]),
             json.dumps([p["id"] for p in result["retrieved"]]), result["status"]))
        db.commit()
    return appeal_id


def _appeal_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["retrieved_ids"] = json.loads(d["retrieved_ids"] or "[]")
    d["citation_valid"] = bool(d["citation_valid"])
    return d


def get_appeal(appeal_id: str) -> dict | None:
    with _lock:
        row = _db().execute("SELECT * FROM appeals WHERE id = ?", (appeal_id,)).fetchone()
    return _appeal_row(row) if row else None


class ReviewError(ValueError):
    pass


def review_appeal(appeal_id: str, decision: str, reviewer: str,
                  final_letter: str | None = None, note: str | None = None) -> dict:
    if decision not in DECISIONS:
        raise ReviewError(f"decision must be one of {sorted(DECISIONS)}")
    appeal = get_appeal(appeal_id)
    if appeal is None:
        raise KeyError(appeal_id)
    if appeal["status"] != "draft_needs_human_review":
        raise ReviewError(f"appeal already reviewed ({appeal['status']})")

    if decision == "edited":
        if not final_letter or not final_letter.strip():
            raise ReviewError("an edited decision needs the edited letter")
        check = validate_citations(final_letter, set(appeal["retrieved_ids"]))
        if not check["valid"]:
            raise ReviewError("edited letter must cite at least one retrieved passage and no others; "
                              f"invalid citations: {check['invalid'] or 'none cited'}")
    elif decision == "approved":
        if not appeal["citation_valid"]:
            raise ReviewError("cannot approve a draft that failed the citation check; edit it instead")
        final_letter = appeal["letter"]
    else:
        final_letter = None

    if final_letter is not None and PLACEHOLDER in final_letter:
        raise ReviewError("the letter still contains a [REVIEWER: ...] placeholder; add the evidence or reject the appeal")

    with _lock:
        db = _db()
        db.execute("UPDATE appeals SET status = ?, reviewer = ?, final_letter = ?, review_note = ?, reviewed_ts = ? "
                   "WHERE id = ?", (decision, reviewer, final_letter, note, _now(), appeal_id))
        db.commit()
    return get_appeal(appeal_id)


def list_appeals(limit: int = 50) -> list[dict]:
    with _lock:
        rows = _db().execute("SELECT * FROM appeals ORDER BY ts DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    return [_appeal_row(r) for r in rows]


def recent_scores(limit: int = 50) -> list[dict]:
    with _lock:
        rows = _db().execute("SELECT id, ts, claim_id, payer, cpt, risk, action, rule_hits FROM score_events "
                             "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["rule_hits"] = json.loads(d["rule_hits"] or "[]")
        out.append(d)
    return out


def summary() -> dict:
    with _lock:
        db = _db()
        scored = db.execute("SELECT action, COUNT(*) AS n FROM score_events GROUP BY action").fetchall()
        appeals = db.execute("SELECT status, COUNT(*) AS n FROM appeals GROUP BY status").fetchall()
    return {"scored_by_action": {r["action"]: r["n"] for r in scored},
            "appeals_by_status": {r["status"]: r["n"] for r in appeals}}
