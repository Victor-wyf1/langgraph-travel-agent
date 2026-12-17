"""Loopback developer & operations console with read-only metrics and audited ops actions."""

from __future__ import annotations

import json
import math
import secrets
import sqlite3
import time
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import events, suppliers
from .app import database, database_path
from .ontology import DEFAULT_ONTOLOGY, OntologyRegistry

ASSETS = Path(__file__).with_name("console")
HOUR = 3_600_000

# All aggregate status and list filters use the same per-trip order/calendar facts.
TRIPS = """
WITH order_counts AS (
  SELECT o.trip,
         SUM(o.status='confirmed') confirmed,
         SUM(o.status='failed') failed,
         SUM(o.status='pending') pending,
         SUM(o.status='confirmed' AND c.receipt IS NULL) missing
  FROM orders o LEFT JOIN calendar c ON c.receipt=o.receipt AND c.trip=o.trip GROUP BY o.trip
), facts AS (
  SELECT t.rowid rowno, t.id, t.day, t.version, t.declined, t.expires,
         COALESCE(o.confirmed,0) confirmed, COALESCE(o.failed,0) failed,
         COALESCE(o.pending,0) pending, COALESCE(o.missing,0) missing,
         json_array_length(t.quote,'$.plans') options,
         COALESCE(
           json_array_length(t.quote,'$.active_domains'),
           json_array_length(t.quote,'$.request.domains'),
           3
         ) expected_items,
         (SELECT e.at FROM events e WHERE e.trip=t.id ORDER BY e.id DESC LIMIT 1) updated
  FROM trips t LEFT JOIN order_counts o ON o.trip=t.id
), states AS (
  SELECT *, CASE WHEN failed+pending+missing>0 THEN 'issue'
                 WHEN expected_items>0 AND confirmed>=expected_items THEN 'complete'
                 WHEN confirmed>0 THEN 'partial' WHEN declined THEN 'declined'
                 WHEN options=0 THEN 'unavailable' ELSE 'quoted' END status
  FROM facts
)
"""


class OperatorAction(BaseModel):
    operator: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=2, max_length=240)


class ProviderToggle(OperatorAction):
    writes_disabled: StrictBool


@contextmanager
def readonly(path: Path):
    try:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=4)
    except sqlite3.OperationalError as error:
        raise HTTPException(503, "等待客户端服务初始化业务数据库") from error
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db
    except sqlite3.OperationalError as error:
        raise HTTPException(503, "业务库暂不可读，请确认客户端已启动并完成初始化") from error
    finally:
        db.close()


def percentile95(values):
    if not values:
        return None
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2)


def make_monitor(path=None, *, ontology: OntologyRegistry = DEFAULT_ONTOLOGY):
    dbpath = database_path(path)
    labels = ontology.labels_map()
    providers = ontology.providers_map()
    app = FastAPI(title="湖行 · 开发者监控", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.client.host if request.client else ""
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            return JSONResponse({"detail": "仅允许本机访问"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=ASSETS), name="console-assets")

    @app.get("/")
    def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/api/overview")
    def overview():
        now = time.time_ns() // 1_000_000
        start = now // HOUR * HOUR - 23 * HOUR
        with readonly(dbpath) as db:
            totals = dict(
                db.execute(
                    TRIPS
                    + """
                SELECT COUNT(*) trips,
                       COALESCE(SUM(confirmed),0) confirmed,
                       COALESCE(SUM(failed),0) failed,
                       COALESCE(SUM(pending),0) pending,
                       COALESCE(SUM(missing),0) missing,
                       COUNT(CASE WHEN status='issue' THEN 1 END) issue_trips FROM states
            """
                ).fetchone()
            )
            totals["calendar"] = db.execute("SELECT COUNT(*) FROM calendar").fetchone()[0]
            rows = db.execute(
                """SELECT at, step, domain, duration FROM events
                   WHERE at>=? AND at<=? ORDER BY at, id""",
                (start, now),
            )
            domains = {
                labels[k]: {
                    "name": labels[k],
                    "provider": providers[k],
                    "queries": 0,
                    "reused": 0,
                    "booked": 0,
                    "failed": 0,
                    "times": [],
                }
                for k in ontology.domain_ids()
            }
            buckets = [{"at": start + n * HOUR, "plans": 0, "failed": 0} for n in range(24)]
            elapsed = []
            for row in rows:
                step = row["step"]
                bucket = buckets[(row["at"] - start) // HOUR]
                if step == "quoted":
                    bucket["plans"] += 1
                    if row["duration"] is not None:
                        elapsed.append(row["duration"])
                if step == "failed":
                    bucket["failed"] += 1
                if row["domain"] in domains:
                    dest = domains[row["domain"]]
                    if step == "search":
                        dest["queries"] += 1
                        if row["duration"] is not None:
                            dest["times"].append(row["duration"])
                    elif step == "reuse":
                        dest["reused"] += 1
                    elif step in ("booked", "failed"):
                        dest[step] += 1
            for dom in domains.values():
                dom["p95"] = percentile95(dom.pop("times"))
            return {
                "now": now,
                "start": start,
                "totals": totals,
                "runs": len(elapsed),
                "p95": percentile95(elapsed),
                "domains": list(domains.values()),
                "buckets": buckets,
            }

    @app.get("/api/trips")
    def trips(
        q: str = Query("", max_length=100),
        status: Literal[
            "all", "issue", "complete", "partial", "quoted", "declined", "unavailable"
        ] = "all",
        offset: int = Query(0, ge=0),
    ):
        with readonly(dbpath) as db:
            rows = db.execute(
                TRIPS
                + """
              SELECT id, day, version, confirmed, failed, pending, missing, status, updated
              FROM states s
              WHERE (?='all' OR status=?) AND
                (instr(lower(id),lower(?))>0 OR EXISTS
                (SELECT 1 FROM orders o WHERE o.trip=s.id AND instr(lower(o.receipt),lower(?))>0))
              ORDER BY updated IS NULL, updated DESC, rowno DESC LIMIT 21 OFFSET ?
            """,
                (status, status, q.strip(), q.strip(), offset),
            ).fetchall()
            return {"rows": [dict(r) for r in rows[:20]], "more": len(rows) > 20}

    @app.get("/api/trips/{trip_id}")
    def detail(trip_id: str):
        with readonly(dbpath) as db:
            row = db.execute(TRIPS + "SELECT * FROM states WHERE id=?", (trip_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "找不到这趟行程")
            quote = json.loads(
                db.execute("SELECT quote FROM trips WHERE id=?", (trip_id,)).fetchone()[0]
            )
            orders = db.execute(
                """SELECT o.kind, o.resource, o.status, o.receipt, c.begins, c.ends,
                          json_extract(o.item,'$.name') name
                   FROM orders o LEFT JOIN calendar c ON c.receipt=o.receipt AND c.trip=o.trip
                   WHERE o.trip=? ORDER BY o.rowid""",
                (trip_id,),
            )
            ev_rows = db.execute(
                """SELECT id, version, run, at, step, domain, duration, details FROM events
                   WHERE trip=? ORDER BY id""",
                (trip_id,),
            )
            req = quote.get("request") or quote.get("draft_request") or {}
            adults = int(req.get("adults") or 0)
            ages = req.get("ages") or []
            return {
                "id": trip_id,
                "version": row["version"],
                "day": row["day"],
                "status": row["status"],
                "people": adults + len(ages),
                "budget": req.get("budget", 0),
                "scenario": req.get("scenario", "normal"),
                "plans": row["options"],
                "reasons": quote.get("reasons", []),
                "token_usage": quote.get("token_usage", {}),
                "orders": [dict(o) for o in orders],
                "events": [dict(e) | {"details": json.loads(e["details"])} for e in ev_rows],
            }

    @app.get("/api/ops/providers")
    def list_provider_controls():
        with readonly(dbpath) as db:
            saved = {
                r["provider"]: dict(r)
                for r in db.execute("SELECT * FROM provider_controls").fetchall()
            }
            return [
                saved.get(
                    prov,
                    {
                        "provider": prov,
                        "writes_disabled": 0,
                        "reason": None,
                        "operator": None,
                        "updated_at": None,
                    },
                )
                for prov in providers.values()
            ]

    @app.post("/api/ops/providers/{provider}/toggle")
    def toggle_provider(provider: str, body: ProviderToggle):
        """Emergency circuit breaker: disable new bookings for a supplier while preserving inquiries."""
        if provider not in set(providers.values()):
            raise HTTPException(404, "未知供应方")
        with database(dbpath, write=True) as db:
            return suppliers.set_provider_write_disabled(
                db,
                provider=provider,
                disabled=body.writes_disabled,
                operator=body.operator,
                reason=body.reason,
                ontology=ontology,
            )

    @app.post("/api/ops/trips/{trip_id}/orders/{kind}/inquire")
    def ops_inquire_order(
        trip_id: str,
        kind: str,
        body: OperatorAction,
    ):
        """Operator action: query supplier by original idempotency key and reconcile local order."""
        if not ontology.has_domain(kind):
            raise HTTPException(404, "未知业务分项")
        with database(dbpath, write=True) as db:
            if not db.execute("SELECT 1 FROM trips WHERE id=?", (trip_id,)).fetchone():
                raise HTTPException(404, "找不到这趟行程")
            try:
                return suppliers.inquire_pending_order(
                    db,
                    trip_id=trip_id,
                    kind=kind,
                    operator=body.operator,
                    reason=body.reason,
                    ontology=ontology,
                )
            except LookupError as err:
                raise HTTPException(404, str(err)) from err

    @app.post("/api/ops/trips/{trip_id}/calendar/sync")
    def ops_resync_calendar(trip_id: str, body: OperatorAction):
        """Operator action: idempotently backfill/replay calendar outbox for confirmed orders."""
        with database(dbpath, write=True) as db:
            t_row = db.execute("SELECT version FROM trips WHERE id=?", (trip_id,)).fetchone()
            if t_row is None:
                raise HTTPException(404, "找不到这趟行程")
            version = t_row["version"]
            run = secrets.token_hex(6)
            confirmed = db.execute(
                "SELECT * FROM orders WHERE trip=? AND status='confirmed' AND receipt IS NOT NULL",
                (trip_id,),
            ).fetchall()
            for o in confirmed:
                item = json.loads(o["item"])
                suppliers.enqueue_calendar_outbox(
                    db, receipt=o["receipt"], trip_id=trip_id, item=item
                )
                # Force outbox entry back to pending if calendar row was missing/deleted.
                has_cal = db.execute(
                    "SELECT 1 FROM calendar WHERE receipt=?", (o["receipt"],)
                ).fetchone()
                if not has_cal:
                    db.execute(
                        "UPDATE calendar_outbox SET status='pending' WHERE receipt=?",
                        (o["receipt"],),
                    )
            synced = suppliers.process_calendar_outbox(
                db, trip_id=trip_id, version=version, run=run, ontology=ontology
            )
            events.audit(
                db,
                trip_id,
                version,
                run,
                "ops_resync",
                operator=body.operator,
                reason=body.reason,
                synced=synced,
            )
            cal_count = db.execute(
                "SELECT COUNT(*) FROM calendar WHERE trip=?", (trip_id,)
            ).fetchone()[0]
            return {"trip_id": trip_id, "synced": synced, "calendar_events": cal_count}

    return app


app = make_monitor()
