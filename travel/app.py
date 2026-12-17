"""FastAPI session & transaction gateway driving the stateful LangGraph + DeepSeek workflow."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool

from . import events, suppliers
from .graph import build_trip_graph
from .intake import extract, route_text
from .llm import LLMNotConfiguredError
from .ontology import DEFAULT_ONTOLOGY, ZONE, OntologyRegistry
from .planner import Request, reusable_candidates

STATIC = Path(__file__).with_name("static")
QUOTE_SECONDS = 15 * 60
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS preferences (
    owner TEXT PRIMARY KEY REFERENCES sessions(id),
    priority TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trips (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL REFERENCES sessions(id),
    version INTEGER NOT NULL,
    day TEXT NOT NULL,
    quote TEXT NOT NULL,
    expires INTEGER NOT NULL,
    chosen TEXT,
    declined INTEGER NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT 'awaiting_confirmation'
);
CREATE INDEX IF NOT EXISTS trips_owner ON trips(owner);
CREATE TABLE IF NOT EXISTS orders (
    trip TEXT NOT NULL REFERENCES trips(id),
    kind TEXT NOT NULL,
    resource TEXT NOT NULL,
    day TEXT NOT NULL,
    qty INTEGER NOT NULL,
    status TEXT NOT NULL,
    receipt TEXT UNIQUE,
    item TEXT NOT NULL,
    idempotency_key TEXT,
    supplier_order_id TEXT,
    plan_version INTEGER,
    amount INTEGER,
    currency TEXT DEFAULT 'CNY',
    terms TEXT,
    PRIMARY KEY(trip, kind)
);
CREATE INDEX IF NOT EXISTS orders_stock ON orders(day, resource, status);
CREATE TABLE IF NOT EXISTS calendar (
    receipt TEXT PRIMARY KEY REFERENCES orders(receipt),
    trip TEXT NOT NULL,
    title TEXT NOT NULL,
    place TEXT NOT NULL,
    begins TEXT NOT NULL,
    ends TEXT NOT NULL
);
"""


class Version(BaseModel):
    version: int = Field(ge=1)


class Description(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class Edit(Version):
    request: Request


class ExpectedItemTerms(BaseModel):
    provider: str | None = None
    resource: str | None = None
    qty: int | None = None
    day: str | None = None
    due: int | None = None
    currency: str | None = None
    terms: str | None = None


class Confirm(Version):
    plan_id: str
    items: list[str] = Field(min_length=1, max_length=12)
    confirmed: StrictBool
    retry_failed: StrictBool = False
    simulate_calendar_fail: StrictBool = False
    expected_terms: dict[str, ExpectedItemTerms] | None = None


class ChatTurn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    scenario: Literal["normal", "sold_am", "hotel_fail", "hotel_timeout"] = "normal"


class ResumeInput(BaseModel):
    text: str | None = Field(default=None, max_length=500)
    request: Request | None = None


class PreferenceUpdate(BaseModel):
    priority: Literal["walk", "price"]
    source: str = Field(default="user_explicit", min_length=1, max_length=100)


class SupplierCallbackBody(BaseModel):
    event_id: str = Field(min_length=1, max_length=120)
    order_id: str = Field(min_length=1, max_length=120)
    status: Literal["confirmed", "failed", "pending"]
    receipt: str | None = None


def database(path, *, write: bool = False):
    @contextmanager
    def session():
        db = sqlite3.connect(path, timeout=8, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        finally:
            db.close()

    return session()


def _ensure_migrations(db) -> None:
    """Safely upgrade older travel.sqlite3 files if columns were missing."""
    trip_cols = {r[1] for r in db.execute("PRAGMA table_info(trips)").fetchall()}
    if "stage" not in trip_cols:
        db.execute("ALTER TABLE trips ADD COLUMN stage TEXT NOT NULL DEFAULT 'awaiting_confirmation'")
    order_cols = {r[1] for r in db.execute("PRAGMA table_info(orders)").fetchall()}
    for col, ddl in (
        ("idempotency_key", "TEXT"),
        ("supplier_order_id", "TEXT"),
        ("plan_version", "INTEGER"),
        ("amount", "INTEGER"),
        ("currency", "TEXT DEFAULT 'CNY'"),
        ("terms", "TEXT"),
    ):
        if col not in order_cols:
            db.execute(f"ALTER TABLE orders ADD COLUMN {col} {ddl}")


def owned(db, trip_id: str, owner: str, *, action: str = "read_trip"):
    row = db.execute("SELECT * FROM trips WHERE id=? AND owner=?", (trip_id, owner)).fetchone()
    if row is None:
        raise HTTPException(404, "找不到这趟行程")
    return row


def verify_ownership_or_audit(path: Path, trip_id: str, owner: str, action: str):
    with database(path) as db:
        row = db.execute("SELECT * FROM trips WHERE id=? AND owner=?", (trip_id, owner)).fetchone()
    if row is None:
        with database(path, write=True) as db:
            events.record_security(
                db,
                actor=owner,
                target_trip=trip_id,
                action=action,
                allowed=False,
                reason="not_owner_or_not_found",
            )
        raise HTTPException(404, "找不到这趟行程")
    return row


@contextmanager
def booking_transaction(path: Path, trip_id: str, owner: str, requested_version: int):
    try:
        with database(path, write=True) as db:
            yield db
    except HTTPException as error:
        if error.status_code in (409, 422):
            with database(path, write=True) as db:
                row = db.execute(
                    "SELECT * FROM trips WHERE id=? AND owner=?", (trip_id, owner)
                ).fetchone()
                if row is not None:
                    events.audit(
                        db,
                        trip_id,
                        row["version"],
                        secrets.token_hex(6),
                        "rejected",
                        requested_version=requested_version,
                        reason=error.detail,
                    )
        raise


def check_version(row, version: int) -> None:
    if row["version"] != version or row["declined"]:
        raise HTTPException(409, "这份方案已更新或已放弃，请重新载入")


def snapshot(db, row) -> dict[str, Any]:
    orders = db.execute(
        "SELECT kind, status, receipt, supplier_order_id FROM orders WHERE trip=? ORDER BY rowid",
        (row["id"],),
    )
    quote = json.loads(row["quote"])
    base = {
        "id": row["id"],
        "version": row["version"],
        "expires": row["expires"],
        "chosen": row["chosen"],
        "declined": bool(row["declined"]),
        "stage": row["stage"] if "stage" in row.keys() else quote.get("stage", "awaiting_confirmation"),
        "orders": [
            {
                "kind": o["kind"],
                "status": o["status"],
                "receipt": o["receipt"],
                **(
                    {"supplier_order_id": o["supplier_order_id"]}
                    if o["supplier_order_id"]
                    else {}
                ),
            }
            for o in orders
        ],
    }
    for k in ("request", "plans", "trace", "reasons"):
        base[k] = quote.get(k, [] if k != "request" else {})
    if "active_domains" in quote:
        base["active_domains"] = quote["active_domains"]
    for extra in ("draft_request", "missing_fields", "clarification_question", "reply_message", "token_usage"):
        if extra in quote and quote[extra]:
            base[extra] = quote[extra]
    return base


def database_path(path=None) -> Path:
    return Path(
        path or os.getenv("TRAVEL_DB") or STATIC.parents[1] / ".demo-data" / "travel.sqlite3"
    )


def checkpoint_path(dbpath: Path) -> Path:
    return dbpath.with_name(dbpath.name + ".ckpt")


def make_app(
    path=None,
    *,
    llm: BaseChatModel | None = None,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
):
    dbpath = database_path(path)
    ckpt_file = checkpoint_path(dbpath)
    ckpt_state: dict[str, Any] = {"conn": None, "saver": None, "graph": None, "resumes": 0}

    def ensure_runtime():
        if ckpt_state["graph"] is None:
            dbpath.parent.mkdir(parents=True, exist_ok=True)
            with database(dbpath, write=True) as db:
                db.executescript(SCHEMA + events.SCHEMA + suppliers.SUPPLIER_SCHEMA)
                _ensure_migrations(db)
            conn = sqlite3.connect(str(ckpt_file), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            saver = SqliteSaver(conn)
            saver.setup()
            ckpt_state["conn"] = conn
            ckpt_state["saver"] = saver
            ckpt_state["graph"] = build_trip_graph(
                llm=llm, checkpointer=saver, ontology=ontology
            )
        return ckpt_state["graph"]

    @asynccontextmanager
    async def lifespan(app):
        ensure_runtime()
        try:
            yield
        finally:
            if ckpt_state["conn"] is not None:
                ckpt_state["conn"].close()
                ckpt_state["conn"] = None
                ckpt_state["saver"] = None
                ckpt_state["graph"] = None

    app = FastAPI(title="湖行 · 旅行规划 Agent", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(LLMNotConfiguredError)
    async def handle_missing_llm(_request: HttpRequest, exc: LLMNotConfiguredError):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    def thread_cfg(trip_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": trip_id}}

    def identity(http: HttpRequest) -> str:
        ensure_runtime()
        key = http.cookies.get("travel_session", "")
        with database(dbpath) as db:
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (key,)).fetchone():
                raise HTTPException(401, "请先打开演示首页建立会话")
        return key

    def extract_quote_from_graph(
        trip_id: str,
        start_ns: int,
        end_ns: int,
        used: dict[str, int],
    ) -> dict[str, Any]:
        graph = ensure_runtime()
        gstate = graph.get_state(thread_cfg(trip_id))
        values = gstate.values
        interrupt_payload = (
            gstate.tasks[0].interrupts[0].value
            if gstate.tasks and gstate.tasks[0].interrupts
            else None
        )
        stage = values.get("stage", "awaiting_confirmation")
        active = values.get("active_domains") or ontology.normalize_active_domains(
            (values.get("request") or {}).get("domains")
        )
        result: dict[str, Any] = {
            "request": values.get("request") or values.get("draft_request") or {},
            "draft_request": values.get("draft_request") or {},
            "active_domains": active,
            "plans": values.get("plans") or [],
            "trace": values.get("trace") or [],
            "reasons": values.get("reasons") or [],
            "missing_fields": values.get("missing_fields") or [],
            "clarification_question": values.get("clarification_question") or "",
            "reply_message": values.get("reply_message") or "",
            "stage": stage,
            "interrupt": interrupt_payload,
            "search_round": values.get("search_round", 0),
            "token_usage": values.get("token_usage") or {},
            "used": used,
            "candidates": values.get("candidates") or {k: [] for k in active},
            "execution": {
                "run": secrets.token_hex(6),
                "start": start_ns,
                "end": end_ns,
            },
        }
        return result

    def run_structured_trip(
        trip_id: str,
        req: Request,
        *,
        version: int = 1,
        previous: dict[str, Any] | None = None,
        resume_checkpoint: bool = False,
    ) -> dict[str, Any]:
        graph = ensure_runtime()
        try:
            active = req.active_domains(ontology)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        data = req.model_dump(mode="json")
        if data.get("domains") is not None:
            data["domains"] = active
        with database(dbpath) as db:
            used = suppliers.used_stock(db, data["day"])
        reuse = (
            reusable_candidates(previous, data, used, ontology=ontology)
            if previous
            else {}
        )
        cfg = thread_cfg(trip_id)
        start = time.time_ns()
        has_ckpt = resume_checkpoint and bool(graph.get_state(cfg).next)
        if has_ckpt:
            ckpt_state["resumes"] += 1
            graph.invoke(
                Command(
                    resume={
                        "type": "edit",
                        "plan_version": version,
                        "request": data,
                        "used": used,
                        "reuse": reuse,
                    }
                ),
                cfg,
            )
        else:
            graph.invoke(
                {
                    "trip_id": trip_id,
                    "plan_version": version,
                    "input_mode": "structured",
                    "request": data,
                    "used": used,
                    "reuse": reuse,
                },
                cfg,
            )
        end = time.time_ns()
        return extract_quote_from_graph(trip_id, start, end, used)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/session")
    def session(http: HttpRequest, response: Response):
        ensure_runtime()
        owner = http.cookies.get("travel_session", "")
        with database(dbpath, write=True) as db:
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (owner,)).fetchone():
                owner = secrets.token_urlsafe(32)
                db.execute("INSERT INTO sessions VALUES (?)", (owner,))
                response.set_cookie(
                    "travel_session",
                    owner,
                    httponly=True,
                    samesite="strict",
                    max_age=60 * 60 * 24 * 30,
                )
            latest = db.execute(
                "SELECT * FROM trips WHERE owner=? ORDER BY rowid DESC LIMIT 1", (owner,)
            ).fetchone()
            pref = db.execute(
                "SELECT priority FROM preferences WHERE owner=?", (owner,)
            ).fetchone()
            last_booking = db.execute(
                """SELECT t.quote FROM events e JOIN trips t ON t.id=e.trip
                   WHERE t.owner=? AND e.step='booked'
                   ORDER BY e.id DESC LIMIT 1""",
                (owner,),
            ).fetchone()
            last_priority = (
                pref["priority"]
                if pref
                else (
                    json.loads(last_booking["quote"])["request"]["priority"]
                    if last_booking
                    else None
                )
            )
            today = datetime.now(ZONE).date()
            saturday = today + timedelta(days=(5 - today.weekday()) % 7 or 7)
            return {
                "trip": snapshot(db, latest) if latest else None,
                "last_booked_priority": last_priority,
                "default_day": saturday,
                "min_day": today + timedelta(days=1),
                "max_day": today + timedelta(days=365),
            }

    @app.get("/api/preferences")
    def read_preferences(http: HttpRequest):
        owner = identity(http)
        with database(dbpath) as db:
            row = db.execute("SELECT * FROM preferences WHERE owner=?", (owner,)).fetchone()
            return dict(row) if row else {"priority": None, "source": None}

    @app.put("/api/preferences")
    def update_preferences(body: PreferenceUpdate, http: HttpRequest):
        owner = identity(http)
        ts = suppliers.now_ms()
        with database(dbpath, write=True) as db:
            db.execute(
                """INSERT INTO preferences(owner, priority, source, updated_at)
                   VALUES (?,?,?,?)
                   ON CONFLICT(owner) DO UPDATE SET
                       priority=excluded.priority,
                       source=excluded.source,
                       updated_at=excluded.updated_at""",
                (owner, body.priority, body.source, ts),
            )
        return {"priority": body.priority, "source": body.source, "updated_at": ts}

    @app.delete("/api/preferences")
    def delete_preferences(http: HttpRequest):
        owner = identity(http)
        with database(dbpath, write=True) as db:
            db.execute("DELETE FROM preferences WHERE owner=?", (owner,))
        return {"deleted": True}

    @app.get("/api/ontology")
    def get_ontology():
        """Inspect registered spatial objects, transfer links, domain concepts, and relations."""
        return ontology.export_schema()

    @app.post("/api/intake")
    def intake(body: Description):
        ensure_runtime()
        return route_text(body.text, llm=llm, ontology=ontology)

    @app.post("/api/requirements/parse")
    def parse(body: Description):
        ensure_runtime()
        return extract(body.text, llm=llm, ontology=ontology)

    @app.post("/api/chat", status_code=201)
    def chat_create(body: ChatTurn, http: HttpRequest):
        """Start a conversational trip directly from natural language via the LangGraph StateGraph."""
        owner = identity(http)
        graph = ensure_runtime()
        trip_id = secrets.token_urlsafe(12)
        start = time.time_ns()
        graph.invoke(
            {
                "trip_id": trip_id,
                "plan_version": 1,
                "input_mode": "text",
                "user_text": body.text,
                "draft_request": {"scenario": body.scenario},
                "used": {},
                "reuse": {},
            },
            thread_cfg(trip_id),
        )
        gstate = graph.get_state(thread_cfg(trip_id)).values
        day_str = (
            (gstate.get("request") or {}).get("day")
            or (gstate.get("draft_request") or {}).get("day")
            or str(datetime.now(ZONE).date() + timedelta(days=7))
        )
        with database(dbpath) as db:
            used = suppliers.used_stock(db, day_str)
        # If the first turn already had complete constraints and ran search with empty used={},
        # re-verify if stock was actually used on that day.
        if gstate.get("request") and used:
            data = run_structured_trip(
                trip_id,
                Request.model_validate(gstate["request"]),
                version=1,
                resume_checkpoint=True,
            )
        else:
            data = extract_quote_from_graph(trip_id, start, time.time_ns(), used)

        with database(dbpath, write=True) as db:
            db.execute(
                """INSERT INTO trips(id, owner, version, day, quote, expires, stage)
                   VALUES (?,?,1,?,?,?,?)""",
                (
                    trip_id,
                    owner,
                    day_str,
                    json.dumps(data, ensure_ascii=False),
                    int(time.time()) + QUOTE_SECONDS,
                    data["stage"],
                ),
            )
            if data.get("request") and data.get("trace"):
                events.record_quote(db, trip_id, 1, data)
            else:
                events.audit(
                    db,
                    trip_id,
                    1,
                    data["execution"]["run"],
                    data["stage"],
                    missing=data.get("missing_fields", []),
                    intent=gstate.get("intent"),
                )
            return snapshot(db, owned(db, trip_id, owner))

    @app.post("/api/trips/{trip_id}/resume")
    def resume_trip(trip_id: str, body: ResumeInput, http: HttpRequest):
        """Resume a paused LangGraph checkpoint (clarify_gate or decision_gate) after ownership check."""
        owner = identity(http)
        row = verify_ownership_or_audit(dbpath, trip_id, owner, "resume_checkpoint")
        if row["declined"]:
            raise HTTPException(409, "此行程已放弃")
        if row["chosen"]:
            raise HTTPException(409, "这趟行程已有预约记录，请使用确认接口或新建行程")

        graph = ensure_runtime()
        cfg = thread_cfg(trip_id)
        gstate = graph.get_state(cfg)
        if not gstate.next:
            raise HTTPException(409, "当前行程没有处于待恢复的暂停点")

        previous = json.loads(row["quote"]) if row["expires"] > time.time() else None
        had_plans = bool(previous and previous.get("plans"))
        next_version = row["version"] + 1 if had_plans else row["version"]

        if body.request is not None:
            data = run_structured_trip(
                trip_id,
                body.request,
                version=next_version,
                previous=previous if had_plans else None,
                resume_checkpoint=True,
            )
        elif body.text:
            day_guess = row["day"]
            with database(dbpath) as db:
                used = suppliers.used_stock(db, day_guess)
            start = time.time_ns()
            ckpt_state["resumes"] += 1
            if "decision_gate" in gstate.next:
                payload: dict[str, Any] = {
                    "type": "edit",
                    "plan_version": next_version,
                    "text": body.text,
                    "used": used,
                    "reuse": {},
                }
            else:
                payload = {"text": body.text, "used": used, "plan_version": next_version}
            graph.invoke(Command(resume=payload), cfg)
            data = extract_quote_from_graph(trip_id, start, time.time_ns(), used)
        else:
            raise HTTPException(422, "请提供补充文本或完整条件")

        day_str = (data.get("request") or {}).get("day") or row["day"]
        with database(dbpath, write=True) as db:
            owned(db, trip_id, owner)
            db.execute(
                "UPDATE trips SET version=?, day=?, quote=?, expires=?, stage=? WHERE id=?",
                (
                    next_version,
                    str(day_str),
                    json.dumps(data, ensure_ascii=False),
                    int(time.time()) + QUOTE_SECONDS,
                    data["stage"],
                    trip_id,
                ),
            )
            if data.get("trace"):
                events.record_quote(db, trip_id, next_version, data)
            else:
                events.audit(
                    db,
                    trip_id,
                    next_version,
                    data["execution"]["run"],
                    data["stage"],
                    missing=data.get("missing_fields", []),
                )
            return snapshot(db, owned(db, trip_id, owner))

    @app.get("/api/trips/{trip_id}/checkpoint")
    def inspect_checkpoint(trip_id: str, http: HttpRequest):
        owner = identity(http)
        verify_ownership_or_audit(dbpath, trip_id, owner, "read_checkpoint")
        graph = ensure_runtime()
        st = graph.get_state(thread_cfg(trip_id))
        interrupt_val = (
            st.tasks[0].interrupts[0].value if st.tasks and st.tasks[0].interrupts else None
        )
        return {
            "trip_id": trip_id,
            "next": list(st.next),
            "stage": st.values.get("stage"),
            "plan_version": st.values.get("plan_version"),
            "search_round": st.values.get("search_round", 0),
            "interrupt": interrupt_val,
            "token_usage": st.values.get("token_usage") or {},
        }

    @app.get("/api/trips/{trip_id}/stream")
    def stream_progress(
        trip_id: str,
        http: HttpRequest,
        after: int = Query(0, ge=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ):
        """SSE progress stream delivering ordered, version-tagged events for an owned trip (SEC-001)."""
        owner = identity(http)
        verify_ownership_or_audit(dbpath, trip_id, owner, "subscribe_progress")
        cursor = after
        if last_event_id and last_event_id.isdigit():
            cursor = max(cursor, int(last_event_id))

        with database(dbpath) as db:
            rows = db.execute(
                """SELECT id, version, run, at, step, domain, duration, details
                   FROM events WHERE trip=? AND id>? ORDER BY id""",
                (trip_id, cursor),
            ).fetchall()

        def event_gen():
            for r in rows:
                payload = {
                    "seq": r["id"],
                    "trip_id": trip_id,
                    "plan_version": r["version"],
                    "run": r["run"],
                    "at": r["at"],
                    "step": r["step"],
                    "domain": r["domain"],
                    "duration": r["duration"],
                    "details": json.loads(r["details"]),
                }
                yield f"id: {r['id']}\nevent: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/trips", status_code=201)
    def create(req: Request, http: HttpRequest):
        owner = identity(http)
        trip_id = secrets.token_urlsafe(12)
        data = run_structured_trip(trip_id, req, version=1, resume_checkpoint=False)
        with database(dbpath, write=True) as db:
            db.execute(
                """INSERT INTO trips(id, owner, version, day, quote, expires, stage)
                   VALUES (?,?,1,?,?,?,?)""",
                (
                    trip_id,
                    owner,
                    str(req.day),
                    json.dumps(data, ensure_ascii=False),
                    int(time.time()) + QUOTE_SECONDS,
                    data["stage"],
                ),
            )
            events.record_quote(db, trip_id, 1, data)
            return snapshot(db, owned(db, trip_id, owner))

    @app.get("/api/trips/{trip_id}")
    def read(trip_id: str, http: HttpRequest):
        owner = identity(http)
        verify_ownership_or_audit(dbpath, trip_id, owner, "read_trip")
        with database(dbpath) as db:
            return snapshot(db, owned(db, trip_id, owner))

    @app.put("/api/trips/{trip_id}")
    def edit(trip_id: str, edit: Edit, http: HttpRequest):
        owner = identity(http)

        def editable(db):
            row = owned(db, trip_id, owner)
            check_version(row, edit.version)
            if row["chosen"]:
                raise HTTPException(409, "这趟行程已有预约记录，请新建行程来比较其他方案")
            return row

        with database(dbpath) as db:
            row = editable(db)
            previous = json.loads(row["quote"]) if row["expires"] > time.time() else None
        next_version = edit.version + 1
        data = run_structured_trip(
            trip_id,
            edit.request,
            version=next_version,
            previous=previous,
            resume_checkpoint=True,
        )
        with database(dbpath, write=True) as db:
            editable(db)
            db.execute(
                "UPDATE trips SET version=version+1, day=?, quote=?, expires=?, stage=? WHERE id=?",
                (
                    str(edit.request.day),
                    json.dumps(data, ensure_ascii=False),
                    int(time.time()) + QUOTE_SECONDS,
                    data["stage"],
                    trip_id,
                ),
            )
            events.record_quote(db, trip_id, next_version, data)
            return snapshot(db, owned(db, trip_id, owner))

    @app.post("/api/trips/{trip_id}/decline")
    def decline(trip_id: str, body: Version, http: HttpRequest):
        owner = identity(http)
        graph = ensure_runtime()
        with database(dbpath, write=True) as db:
            row = owned(db, trip_id, owner)
            check_version(row, body.version)
            if row["chosen"]:
                raise HTTPException(409, "此行程已提交过预约")
            db.execute("UPDATE trips SET declined=1, stage='declined' WHERE id=?", (trip_id,))
            events.audit(db, trip_id, body.version, secrets.token_hex(6), "declined")
            snap = snapshot(db, owned(db, trip_id, owner))
        cfg = thread_cfg(trip_id)
        if "decision_gate" in graph.get_state(cfg).next:
            graph.invoke(Command(resume={"type": "decline"}), cfg)
        return snap

    @app.post("/api/trips/{trip_id}/renew")
    def renew(trip_id: str, body: Version, http: HttpRequest):
        owner = identity(http)
        with database(dbpath, write=True) as db:
            row = owned(db, trip_id, owner)
            check_version(row, body.version)
            if not row["chosen"]:
                raise HTTPException(409, "请重新生成可选行程")
            if date.fromisoformat(row["day"]) <= datetime.now(ZONE).date():
                raise HTTPException(409, "行程已到出发日，请新建行程")
            db.execute(
                "UPDATE trips SET version=version+1, expires=? WHERE id=?",
                (int(time.time()) + QUOTE_SECONDS, trip_id),
            )
            events.audit(db, trip_id, body.version + 1, secrets.token_hex(6), "renewed")
            return snapshot(db, owned(db, trip_id, owner))

    @app.post("/api/trips/{trip_id}/confirm")
    def confirm(trip_id: str, body: Confirm, http: HttpRequest):
        owner = identity(http)
        verify_ownership_or_audit(dbpath, trip_id, owner, "confirm_booking")
        graph = ensure_runtime()

        with booking_transaction(dbpath, trip_id, owner, body.version) as db:
            row = owned(db, trip_id, owner)
            labels = ontology.labels_map()
            if (
                not body.confirmed
                or len(set(body.items)) != len(body.items)
                or any(not ontology.has_domain(k) for k in body.items)
            ):
                raise HTTPException(422, "请明确确认本次要提交的有效业务分项")
            check_version(row, body.version)
            quote_data = json.loads(row["quote"])
            plan = next((p for p in quote_data["plans"] if p["id"] == body.plan_id), None)
            if not plan or (row["chosen"] and row["chosen"] != body.plan_id):
                raise HTTPException(409, "请选择当前行程的有效方案")

            existing_orders = {
                r["kind"]: dict(r)
                for r in db.execute("SELECT * FROM orders WHERE trip=?", (trip_id,)).fetchall()
            }
            items = [
                i
                for i in plan["items"]
                if i["kind"] in body.items
                and (
                    i["kind"] not in existing_orders
                    or existing_orders[i["kind"]]["status"] == "pending"
                    or (existing_orders[i["kind"]]["status"] == "failed" and body.retry_failed)
                )
            ]
            if not items:
                events.audit(
                    db, trip_id, body.version, secrets.token_hex(6), "replay", items=body.items
                )
                return snapshot(db, row)

            if (
                row["expires"] <= time.time()
                or date.fromisoformat(row["day"]) <= datetime.now(ZONE).date()
            ):
                raise HTTPException(409, "报价已过期，请刷新报价后重新确认")

            # SEC-002 exact authorization binding: if caller supplies expected item terms/amounts,
            # reject immediately if any field drifted since user confirmation!
            if body.expected_terms:
                for i in items:
                    exp = body.expected_terms.get(i["kind"])
                    if exp is None:
                        continue
                    checks = (
                        (exp.provider is not None and exp.provider != i.get("provider")),
                        (exp.resource is not None and exp.resource != i["resource"]),
                        (exp.qty is not None and exp.qty != i["qty"]),
                        (exp.day is not None and exp.day != row["day"]),
                        (exp.due is not None and exp.due != i["due"]),
                        (exp.currency is not None and exp.currency != i.get("currency", "CNY")),
                        (exp.terms is not None and exp.terms != i["terms"]),
                    )
                    if any(checks):
                        raise HTTPException(409, "分项条款或金额已变化，旧确认已失效，请重新确认")

            used = suppliers.used_stock(db, row["day"])
            for i in items:
                # If an item is already 'pending' for THIS trip, its own held qty is already in used.
                prev_ord = existing_orders.get(i["kind"])
                already_held = (
                    prev_ord["qty"]
                    if prev_ord
                    and prev_ord["status"] == "pending"
                    and prev_ord["resource"] == i["resource"]
                    else 0
                )
                if used.get(i["resource"], 0) - already_held + i["qty"] > i["stock"]:
                    raise HTTPException(
                        409, labels.get(i["kind"], i["kind"]) + "库存已变化，请重新规划或另选分项"
                    )

            db.execute("UPDATE trips SET chosen=? WHERE id=?", (plan["id"], trip_id))
            run = secrets.token_hex(6)
            events.audit(
                db,
                trip_id,
                body.version,
                run,
                "confirm",
                items=[i["kind"] for i in items],
                plan=plan["id"],
                retry=body.retry_failed,
            )

            any_booked = False
            scenario = quote_data["request"].get("scenario", "normal")
            for i in items:
                kind = i["kind"]
                prev_ord = existing_orders.get(kind)
                if prev_ord and prev_ord["status"] == "pending" and prev_ord["idempotency_key"]:
                    # Reconcile unknown/pending order using the EXACT original idempotency key!
                    idem_key = prev_ord["idempotency_key"]
                    first_attempt = False
                elif prev_ord and prev_ord["status"] == "failed" and body.retry_failed:
                    idem_key = suppliers.make_idempotency_key(
                        trip_id,
                        body.version,
                        plan["id"],
                        kind,
                        i["resource"],
                        row["day"],
                        i["qty"],
                        i["due"],
                        i["terms"],
                        attempt=1,
                    )
                    first_attempt = False
                else:
                    idem_key = suppliers.make_idempotency_key(
                        trip_id,
                        body.version,
                        plan["id"],
                        kind,
                        i["resource"],
                        row["day"],
                        i["qty"],
                        i["due"],
                        i["terms"],
                        attempt=0,
                    )
                    first_attempt = kind not in existing_orders

                res = suppliers.submit_booking_item(
                    db,
                    trip_id=trip_id,
                    version=body.version,
                    run=run,
                    day=row["day"],
                    item=i,
                    idempotency_key=idem_key,
                    scenario=scenario,
                    first_attempt=first_attempt,
                    simulate_calendar_fail=body.simulate_calendar_fail,
                    ontology=ontology,
                )
                if res["status"] == "confirmed":
                    any_booked = True

            if any_booked:
                priority = quote_data["request"].get("priority", "walk")
                db.execute(
                    """INSERT INTO preferences(owner, priority, source, updated_at)
                       VALUES (?,?,?,?)
                       ON CONFLICT(owner) DO UPDATE SET
                           priority=excluded.priority,
                           source=excluded.source,
                           updated_at=excluded.updated_at""",
                    (owner, priority, f"booked_trip:{trip_id}", suppliers.now_ms()),
                )

            confirmed_count = db.execute(
                "SELECT COUNT(*) FROM orders WHERE trip=? AND status='confirmed'",
                (trip_id,),
            ).fetchone()[0]
            required_items = len(plan["items"])
            all_done = required_items > 0 and confirmed_count >= required_items
            new_stage = "completed" if all_done else "awaiting_confirmation"
            db.execute("UPDATE trips SET stage=? WHERE id=?", (new_stage, trip_id))
            snap = snapshot(db, owned(db, trip_id, owner))

        # Keep persistent LangGraph checkpoint synchronized with confirmed item progress.
        cfg = thread_cfg(trip_id)
        if "decision_gate" in graph.get_state(cfg).next:
            graph.invoke(
                Command(
                    resume={
                        "type": "book",
                        "plan_id": body.plan_id,
                        "items": body.items,
                        "complete": all_done,
                    }
                ),
                cfg,
            )
        return snap

    @app.post("/api/callbacks/{provider}")
    def supplier_callback(
        provider: str,
        body: SupplierCallbackBody,
        x_supplier_timestamp: str | None = Header(default=None, alias="X-Supplier-Timestamp"),
        x_supplier_signature: str | None = Header(default=None, alias="X-Supplier-Signature"),
    ):
        """Receive and verify HMAC-signed simulated supplier callbacks (SEC-003)."""
        ensure_runtime()
        ts_val: int | None = None
        if x_supplier_timestamp is not None:
            try:
                ts_val = int(x_supplier_timestamp)
            except ValueError:
                ts_val = None
        with database(dbpath, write=True) as db:
            ok, status_code, payload = suppliers.verify_and_apply_callback(
                db,
                provider=provider,
                event_id=body.event_id,
                order_id=body.order_id,
                new_status=body.status,
                receipt=body.receipt,
                timestamp=ts_val,
                signature=x_supplier_signature,
                ontology=ontology,
            )
        return JSONResponse(payload, status_code=status_code)

    @app.get("/api/calendar")
    def calendar(http: HttpRequest):
        owner = identity(http)
        with database(dbpath) as db:
            rows = db.execute(
                """SELECT c.*, o.kind FROM calendar c
                   JOIN trips t ON t.id=c.trip
                   JOIN orders o ON o.receipt=c.receipt
                   WHERE t.owner=? ORDER BY c.begins, c.receipt""",
                (owner,),
            )
            return [dict(r) for r in rows]

    app.state.runtime = ckpt_state
    app.state.dbpath = dbpath
    app.state.ontology = ontology
    return app


app = make_app()
