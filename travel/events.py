"""Append-only, redacted business and security events committed with state changes."""

from __future__ import annotations

import json
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    trip TEXT NOT NULL REFERENCES trips(id),
    version INTEGER NOT NULL,
    run TEXT NOT NULL,
    at INTEGER NOT NULL,
    step TEXT NOT NULL,
    domain TEXT,
    duration REAL,
    details TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_trip ON events(trip, id);
CREATE INDEX IF NOT EXISTS events_at ON events(at);

CREATE TABLE IF NOT EXISTS security_audit (
    id INTEGER PRIMARY KEY,
    at INTEGER NOT NULL,
    actor TEXT NOT NULL,
    target_trip TEXT,
    action TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS security_audit_trip ON security_audit(target_trip, id);
"""


def audit(
    db,
    trip: str,
    version: int,
    run: str,
    step: str,
    *,
    at: int | None = None,
    domain: str | None = None,
    duration: float | None = None,
    **details: Any,
) -> int:
    cursor = db.execute(
        """INSERT INTO events(trip, version, run, at, step, domain, duration, details)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            trip,
            version,
            run,
            at if at is not None else time.time_ns() // 1_000_000,
            step,
            domain,
            duration,
            json.dumps(details, ensure_ascii=False),
        ),
    )
    return int(cursor.lastrowid)


def record_security(
    db,
    *,
    actor: str,
    target_trip: str | None,
    action: str,
    allowed: bool,
    reason: str,
) -> None:
    """Record redacted access-control decision without exposing any trip content (SEC-001)."""
    # Hash/prefix session token so logs remain redacted while distinguishing actors.
    redacted_actor = actor[:8] + "…" if len(actor) > 10 else (actor or "anonymous")
    db.execute(
        """INSERT INTO security_audit(at, actor, target_trip, action, allowed, reason)
           VALUES (?,?,?,?,?,?)""",
        (
            time.time_ns() // 1_000_000,
            redacted_actor,
            target_trip,
            action,
            int(allowed),
            reason,
        ),
    )


def record_quote(db, trip: str, version: int, data: dict[str, Any]) -> None:
    q = data["execution"]
    r = data["request"]
    audit(
        db,
        trip,
        version,
        q["run"],
        "plan",
        at=q["start"] // 1_000_000,
        day=r["day"],
        adults=r["adults"],
        children=len(r["ages"]),
        budget=r["budget"],
        priority=r["priority"],
        allow_pm=r["allow_pm"],
        scenario=r["scenario"],
    )
    for node in sorted(data["trace"], key=lambda item: item["started"]):
        audit(
            db,
            trip,
            version,
            q["run"],
            "reuse" if node["reused"] else "search",
            at=node["started"] // 1_000_000,
            domain=node["node"],
            count=node["count"],
            duration=(node["finished"] - node["started"]) / 1e6,
            tool_calls=len(node.get("tool_calls") or []),
            tokens=(node.get("tokens") or {}).get("total_tokens", 0),
        )
    audit(
        db,
        trip,
        version,
        q["run"],
        "quoted",
        at=q["end"] // 1_000_000,
        duration=(q["end"] - q["start"]) / 1e6,
        options=len(data["plans"]),
        reasons=data["reasons"],
        rounds=data.get("search_round", 1),
        tokens=(data.get("token_usage") or {}).get("total_tokens", 0),
    )
