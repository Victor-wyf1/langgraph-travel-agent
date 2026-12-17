"""Independent simulated suppliers, idempotent booking receipts, signed callbacks, and calendar outbox.

All domain metadata, inventory queries, and provider mappings are resolved dynamically
from OntologyRegistry so newly registered domains inherit full transactional capabilities.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from . import events
from .ontology import DEFAULT_ONTOLOGY, OntologyRegistry, TransferMode

SUPPLIER_SCHEMA = """
CREATE TABLE IF NOT EXISTS supplier_orders (
    idempotency_key TEXT PRIMARY KEY,
    supplier_order_id TEXT UNIQUE NOT NULL,
    provider TEXT NOT NULL,
    trip TEXT NOT NULL,
    kind TEXT NOT NULL,
    resource TEXT NOT NULL,
    day TEXT NOT NULL,
    qty INTEGER NOT NULL,
    amount INTEGER NOT NULL,
    currency TEXT NOT NULL DEFAULT 'CNY',
    terms TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt TEXT UNIQUE,
    reason TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS supplier_orders_stock ON supplier_orders(day, resource, status);
CREATE INDEX IF NOT EXISTS supplier_orders_trip ON supplier_orders(trip, kind);

CREATE TABLE IF NOT EXISTS supplier_call_log (
    id INTEGER PRIMARY KEY,
    trip TEXT,
    provider TEXT NOT NULL,
    action TEXT NOT NULL,
    idempotency_key TEXT,
    outcome TEXT NOT NULL,
    at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_controls (
    provider TEXT PRIMARY KEY,
    writes_disabled INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    operator TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS supplier_callbacks (
    provider TEXT NOT NULL,
    event_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    status TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    reason TEXT,
    received_at INTEGER NOT NULL,
    PRIMARY KEY(provider, event_id)
);

CREATE TABLE IF NOT EXISTS calendar_outbox (
    receipt TEXT PRIMARY KEY,
    trip TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    place TEXT NOT NULL,
    begins TEXT NOT NULL,
    ends TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at INTEGER NOT NULL
);
"""

CALLBACK_WINDOW_SECONDS = 300


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def callback_secret() -> str:
    return os.getenv("TRAVEL_CALLBACK_SECRET", "dev-callback-secret-change-me")


def sign_callback_payload(
    *,
    timestamp: int,
    provider: str,
    event_id: str,
    order_id: str,
    status: str,
    secret: str | None = None,
) -> str:
    key = (secret if secret is not None else callback_secret()).encode("utf-8")
    msg = f"{timestamp}.{provider}.{event_id}.{order_id}.{status}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def make_idempotency_key(
    trip_id: str,
    version: int,
    plan_id: str,
    kind: str,
    resource: str,
    day: str,
    qty: int,
    due: int,
    terms: str,
    attempt: int = 0,
) -> str:
    raw = f"{trip_id}:v{version}:{plan_id}:{kind}:{resource}:{day}:{qty}:{due}:{terms}:a{attempt}"
    return "idem-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _log_call(
    db,
    *,
    trip: str | None,
    provider: str,
    action: str,
    idempotency_key: str | None,
    outcome: str,
) -> None:
    db.execute(
        """INSERT INTO supplier_call_log(trip, provider, action, idempotency_key, outcome, at)
           VALUES (?,?,?,?,?,?)""",
        (trip, provider, action, idempotency_key, outcome, now_ms()),
    )


def used_stock(db, day: str) -> dict[str, int]:
    """Stock held by confirmed or pending orders on a given departure day."""
    rows = db.execute(
        """SELECT resource, SUM(qty) FROM orders
           WHERE day=? AND status IN ('confirmed', 'pending')
           GROUP BY resource""",
        (day,),
    ).fetchall()
    return dict(rows)


def query_domain_inventory(
    kind: str,
    *,
    adults: int,
    ages: list[int],
    used: dict[str, int] | None = None,
    scenario: str = "normal",
    slots: list[str] | None = None,
    min_start: int | None = None,
    max_start: int | None = None,
    prefer_single_unit: bool = False,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> list[dict[str, Any]]:
    """Generic read-only supplier catalog lookup driven by OntologyRegistry."""
    return ontology.query_domain_candidates(
        kind,
        adults=adults,
        ages=ages,
        used=used,
        scenario=scenario,
        slots=slots,
        min_start=min_start,
        max_start=max_start,
        prefer_single_unit=prefer_single_unit,
    )


def lookup_walk_minutes(
    origin: str,
    destination: str,
    *,
    mode: TransferMode = "walk",
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> int | None:
    return ontology.transfer_minutes(origin, destination, mode=mode)


def is_provider_write_disabled(db, provider: str) -> tuple[bool, str | None]:
    row = db.execute(
        "SELECT writes_disabled, reason FROM provider_controls WHERE provider=?",
        (provider,),
    ).fetchone()
    if row and row["writes_disabled"]:
        return True, row["reason"] or "供应方已暂停新增预约"
    return False, None


def set_provider_write_disabled(
    db,
    *,
    provider: str,
    disabled: bool,
    operator: str,
    reason: str,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    if provider not in set(ontology.providers_map().values()):
        raise ValueError(f"未知供应方: {provider}")
    ts = now_ms()
    db.execute(
        """INSERT INTO provider_controls(provider, writes_disabled, reason, operator, updated_at)
           VALUES (?,?,?,?,?)
           ON CONFLICT(provider) DO UPDATE SET
               writes_disabled=excluded.writes_disabled,
               reason=excluded.reason,
               operator=excluded.operator,
               updated_at=excluded.updated_at""",
        (provider, int(disabled), reason, operator, ts),
    )
    return {
        "provider": provider,
        "writes_disabled": bool(disabled),
        "reason": reason,
        "operator": operator,
        "updated_at": ts,
    }


def enqueue_calendar_outbox(db, *, receipt: str, trip_id: str, item: dict[str, Any]) -> None:
    db.execute(
        """INSERT INTO calendar_outbox(receipt, trip, kind, title, place, begins, ends, status, attempts, updated_at)
           VALUES (?,?,?,?,?,?,?,'pending',0,?)
           ON CONFLICT(receipt) DO NOTHING""",
        (
            receipt,
            trip_id,
            item["kind"],
            item["name"],
            item["place"],
            item["begins"],
            item["ends"],
            now_ms(),
        ),
    )


def process_calendar_outbox(
    db,
    *,
    trip_id: str,
    version: int,
    run: str,
    receipt: str | None = None,
    simulate_failure: bool = False,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> int:
    """Idempotently materialize pending calendar_outbox rows into calendar."""
    labels = ontology.labels_map()
    query = "SELECT * FROM calendar_outbox WHERE trip=? AND status!='synced'"
    params: list[Any] = [trip_id]
    if receipt:
        query += " AND receipt=?"
        params.append(receipt)
    rows = db.execute(query, tuple(params)).fetchall()
    synced = 0
    for row in rows:
        ts = now_ms()
        if simulate_failure:
            db.execute(
                """UPDATE calendar_outbox
                   SET status='failed', attempts=attempts+1, last_error=?, updated_at=?
                   WHERE receipt=?""",
                ("模拟日历同步暂不可用", ts, row["receipt"]),
            )
            continue
        before = db.execute(
            "SELECT 1 FROM calendar WHERE receipt=?", (row["receipt"],)
        ).fetchone()
        db.execute(
            """INSERT INTO calendar(receipt, trip, title, place, begins, ends)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(receipt) DO UPDATE SET
                   title=excluded.title,
                   place=excluded.place,
                   begins=excluded.begins,
                   ends=excluded.ends""",
            (
                row["receipt"],
                row["trip"],
                row["title"],
                row["place"],
                row["begins"],
                row["ends"],
            ),
        )
        db.execute(
            """UPDATE calendar_outbox
               SET status='synced', attempts=attempts+1, last_error=NULL, updated_at=?
               WHERE receipt=?""",
            (ts, row["receipt"]),
        )
        if not before:
            events.audit(
                db,
                trip_id,
                version,
                run,
                "synced",
                domain=labels.get(row["kind"], row["kind"]),
                receipt=row["receipt"],
            )
        synced += 1
    return synced


def submit_booking_item(
    db,
    *,
    trip_id: str,
    version: int,
    run: str,
    day: str,
    item: dict[str, Any],
    idempotency_key: str,
    scenario: str = "normal",
    first_attempt: bool = True,
    simulate_calendar_fail: bool = False,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Submit a single item booking to its simulated supplier with strict idempotency."""
    kind = item["kind"]
    labels = ontology.labels_map()
    providers = ontology.providers_map()
    provider = item.get("provider") or providers[kind]

    existing = db.execute(
        "SELECT * FROM supplier_orders WHERE idempotency_key=?",
        (idempotency_key,),
    ).fetchone()
    if existing is not None:
        _log_call(
            db,
            trip=trip_id,
            provider=provider,
            action="inquire",
            idempotency_key=idempotency_key,
            outcome=existing["status"],
        )
        return reconcile_from_supplier(
            db,
            trip_id=trip_id,
            version=version,
            run=run,
            day=day,
            item=item,
            supplier_row=existing,
            simulate_calendar_fail=simulate_calendar_fail,
            ontology=ontology,
        )

    disabled, stop_reason = is_provider_write_disabled(db, provider)
    if disabled:
        _log_call(
            db,
            trip=trip_id,
            provider=provider,
            action="blocked_write",
            idempotency_key=idempotency_key,
            outcome="provider_disabled",
        )
        db.execute(
            """INSERT INTO orders(trip,kind,resource,day,qty,status,receipt,item,
                                  idempotency_key,supplier_order_id,plan_version,amount,currency,terms)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(trip,kind) DO UPDATE SET
                   status=excluded.status,
                   receipt=excluded.receipt,
                   idempotency_key=excluded.idempotency_key,
                   plan_version=excluded.plan_version""",
            (
                trip_id,
                kind,
                item["resource"],
                day,
                item["qty"],
                "failed",
                None,
                json.dumps(item, ensure_ascii=False),
                idempotency_key,
                None,
                version,
                item["due"],
                item.get("currency", "CNY"),
                item["terms"],
            ),
        )
        events.audit(
            db,
            trip_id,
            version,
            run,
            "failed",
            domain=labels.get(kind, kind),
            name=item["name"],
            receipt=None,
            reason=stop_reason,
        )
        return {"kind": kind, "status": "failed", "receipt": None, "reason": stop_reason}

    ts = now_ms()
    supplier_order_id = f"SO-{kind[:2].upper()}-{secrets.token_hex(5).upper()}"
    fail = scenario == "hotel_fail" and kind == "hotel" and first_attempt
    timeout_lost_ack = scenario == "hotel_timeout" and kind == "hotel" and first_attempt

    if fail:
        supplier_status = "failed"
        receipt = None
        reason = "模拟酒店首次拒单"
    else:
        supplier_status = "confirmed"
        receipt = "XL-" + secrets.token_hex(5).upper()
        reason = None

    db.execute(
        """INSERT INTO supplier_orders(
               idempotency_key, supplier_order_id, provider, trip, kind, resource,
               day, qty, amount, currency, terms, status, receipt, reason, created_at, updated_at
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            idempotency_key,
            supplier_order_id,
            provider,
            trip_id,
            kind,
            item["resource"],
            day,
            item["qty"],
            item["due"],
            item.get("currency", "CNY"),
            item["terms"],
            supplier_status,
            receipt,
            reason,
            ts,
            ts,
        ),
    )
    _log_call(
        db,
        trip=trip_id,
        provider=provider,
        action="create",
        idempotency_key=idempotency_key,
        outcome="timeout_after_accept" if timeout_lost_ack else supplier_status,
    )

    if timeout_lost_ack:
        db.execute(
            """INSERT INTO orders(trip,kind,resource,day,qty,status,receipt,item,
                                  idempotency_key,supplier_order_id,plan_version,amount,currency,terms)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(trip,kind) DO UPDATE SET
                   status=excluded.status,
                   receipt=excluded.receipt,
                   idempotency_key=excluded.idempotency_key,
                   supplier_order_id=excluded.supplier_order_id,
                   plan_version=excluded.plan_version""",
            (
                trip_id,
                kind,
                item["resource"],
                day,
                item["qty"],
                "pending",
                None,
                json.dumps(item, ensure_ascii=False),
                idempotency_key,
                supplier_order_id,
                version,
                item["due"],
                item.get("currency", "CNY"),
                item["terms"],
            ),
        )
        events.audit(
            db,
            trip_id,
            version,
            run,
            "pending",
            domain=labels.get(kind, kind),
            name=item["name"],
            supplier_order_id=supplier_order_id,
            reason="供应方响应超时，已转入待核实",
        )
        return {
            "kind": kind,
            "status": "pending",
            "receipt": None,
            "supplier_order_id": supplier_order_id,
            "reason": "供应方响应超时，已转入待核实",
        }

    supplier_row = db.execute(
        "SELECT * FROM supplier_orders WHERE idempotency_key=?",
        (idempotency_key,),
    ).fetchone()
    return reconcile_from_supplier(
        db,
        trip_id=trip_id,
        version=version,
        run=run,
        day=day,
        item=item,
        supplier_row=supplier_row,
        simulate_calendar_fail=simulate_calendar_fail,
        ontology=ontology,
    )


def reconcile_from_supplier(
    db,
    *,
    trip_id: str,
    version: int,
    run: str,
    day: str,
    item: dict[str, Any],
    supplier_row,
    simulate_calendar_fail: bool = False,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Apply authoritative supplier order receipt to local order + transactional calendar outbox."""
    kind = item["kind"]
    labels = ontology.labels_map()
    status = supplier_row["status"]
    receipt = supplier_row["receipt"]
    reason = supplier_row["reason"]

    prev = db.execute(
        "SELECT status, receipt FROM orders WHERE trip=? AND kind=?",
        (trip_id, kind),
    ).fetchone()

    db.execute(
        """INSERT INTO orders(trip,kind,resource,day,qty,status,receipt,item,
                              idempotency_key,supplier_order_id,plan_version,amount,currency,terms)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(trip,kind) DO UPDATE SET
               status=excluded.status,
               receipt=excluded.receipt,
               idempotency_key=excluded.idempotency_key,
               supplier_order_id=excluded.supplier_order_id,
               plan_version=excluded.plan_version""",
        (
            trip_id,
            kind,
            item["resource"],
            day,
            item["qty"],
            status,
            receipt,
            json.dumps(item, ensure_ascii=False),
            supplier_row["idempotency_key"],
            supplier_row["supplier_order_id"],
            version,
            item["due"],
            item.get("currency", "CNY"),
            item["terms"],
        ),
    )

    changed = prev is None or prev["status"] != status or prev["receipt"] != receipt
    if changed:
        events.audit(
            db,
            trip_id,
            version,
            run,
            "booked" if status == "confirmed" else "failed",
            domain=labels.get(kind, kind),
            name=item["name"],
            receipt=receipt,
            supplier_order_id=supplier_row["supplier_order_id"],
            reason=reason,
        )

    if status == "confirmed" and receipt:
        enqueue_calendar_outbox(db, receipt=receipt, trip_id=trip_id, item=item)
        process_calendar_outbox(
            db,
            trip_id=trip_id,
            version=version,
            run=run,
            receipt=receipt,
            simulate_failure=simulate_calendar_fail,
            ontology=ontology,
        )

    return {
        "kind": kind,
        "status": status,
        "receipt": receipt,
        "supplier_order_id": supplier_row["supplier_order_id"],
        "reason": reason,
    }


def inquire_pending_order(
    db,
    *,
    trip_id: str,
    kind: str,
    operator: str = "system",
    reason: str = "幂等键查单对账",
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Read-only supplier inquiry by idempotency_key to resolve a 'pending' order."""
    order = db.execute(
        "SELECT * FROM orders WHERE trip=? AND kind=?",
        (trip_id, kind),
    ).fetchone()
    if order is None:
        raise LookupError("找不到该分项订单")
    trip = db.execute("SELECT version, day FROM trips WHERE id=?", (trip_id,)).fetchone()
    version = trip["version"]
    labels = ontology.labels_map()
    provider = ontology.providers_map()[kind]
    idem = order["idempotency_key"]
    supplier_row = (
        db.execute("SELECT * FROM supplier_orders WHERE idempotency_key=?", (idem,)).fetchone()
        if idem
        else None
    )
    _log_call(
        db,
        trip=trip_id,
        provider=provider,
        action="inquire",
        idempotency_key=idem,
        outcome=supplier_row["status"] if supplier_row else "not_found",
    )
    run = secrets.token_hex(6)
    events.audit(
        db,
        trip_id,
        version,
        run,
        "inquired",
        domain=labels.get(kind, kind),
        operator=operator,
        reason=reason,
        found=bool(supplier_row),
        supplier_status=supplier_row["status"] if supplier_row else None,
    )
    if supplier_row is None:
        return {"kind": kind, "status": order["status"], "receipt": order["receipt"], "found": False}
    item = json.loads(order["item"])
    result = reconcile_from_supplier(
        db,
        trip_id=trip_id,
        version=version,
        run=run,
        day=trip["day"],
        item=item,
        supplier_row=supplier_row,
        ontology=ontology,
    )
    return {**result, "found": True}


def verify_and_apply_callback(
    db,
    *,
    provider: str,
    event_id: str,
    order_id: str,
    new_status: str,
    receipt: str | None,
    timestamp: int | None,
    signature: str | None,
    now_epoch: int | None = None,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> tuple[bool, int, dict[str, Any]]:
    """Verify supplier webhook signature, window, ownership, transition, and idempotency (SEC-003)."""
    now_s = now_epoch if now_epoch is not None else int(time.time())
    ts_ms = now_ms()
    trusted_providers = set(ontology.providers_map().values())

    def reject(code: int, reason: str) -> tuple[bool, int, dict[str, Any]]:
        if event_id:
            db.execute(
                """INSERT INTO supplier_callbacks(provider, event_id, order_id, status, accepted, reason, received_at)
                   VALUES (?,?,?,?,0,?,?)
                   ON CONFLICT(provider, event_id) DO NOTHING""",
                (provider or "unknown", event_id, order_id or "", new_status or "", reason, ts_ms),
            )
        sup = db.execute(
            "SELECT trip FROM supplier_orders WHERE supplier_order_id=?",
            (order_id,),
        ).fetchone()
        if sup:
            t_row = db.execute("SELECT version FROM trips WHERE id=?", (sup["trip"],)).fetchone()
            if t_row:
                events.audit(
                    db,
                    sup["trip"],
                    t_row["version"],
                    secrets.token_hex(6),
                    "callback_rejected",
                    provider=provider,
                    event_id=event_id,
                    order_id=order_id,
                    reason=reason,
                )
        return False, code, {"accepted": False, "reason": reason, "event_id": event_id}

    if provider not in trusted_providers:
        return reject(401, "来源无法验证")
    if not signature or timestamp is None:
        return reject(401, "来源无法验证")
    expected = sign_callback_payload(
        timestamp=timestamp,
        provider=provider,
        event_id=event_id,
        order_id=order_id,
        status=new_status,
    )
    if not hmac.compare_digest(signature, expected):
        return reject(401, "签名无效")
    if abs(now_s - timestamp) > CALLBACK_WINDOW_SECONDS:
        return reject(401, "时间窗失效")

    dup = db.execute(
        "SELECT accepted, reason FROM supplier_callbacks WHERE provider=? AND event_id=?",
        (provider, event_id),
    ).fetchone()
    if dup and dup["accepted"]:
        return True, 200, {"accepted": True, "deduplicated": True, "event_id": event_id}

    sup = db.execute(
        "SELECT * FROM supplier_orders WHERE supplier_order_id=?",
        (order_id,),
    ).fetchone()
    if sup is None or sup["provider"] != provider:
        return reject(404, "订单或供应方不匹配")

    order = db.execute(
        "SELECT * FROM orders WHERE trip=? AND kind=? AND supplier_order_id=?",
        (sup["trip"], sup["kind"], order_id),
    ).fetchone()
    if order is None:
        return reject(404, "订单或供应方不匹配")

    current_status = order["status"]
    allowed_targets = {
        "pending": {"confirmed", "failed"},
        "confirmed": {"confirmed"},
        "failed": set(),
    }
    if new_status not in allowed_targets.get(current_status, set()):
        return reject(409, "状态转换不允许")

    effective_receipt = (
        order["receipt"]
        or receipt
        or sup["receipt"]
        or ("XL-" + secrets.token_hex(5).upper() if new_status == "confirmed" else None)
    )
    db.execute(
        "UPDATE supplier_orders SET status=?, receipt=?, updated_at=? WHERE supplier_order_id=?",
        (new_status, effective_receipt, ts_ms, order_id),
    )
    db.execute(
        """INSERT INTO supplier_callbacks(provider, event_id, order_id, status, accepted, reason, received_at)
           VALUES (?,?,?,?,1,NULL,?)
           ON CONFLICT(provider, event_id) DO UPDATE SET accepted=1, reason=NULL""",
        (provider, event_id, order_id, new_status, ts_ms),
    )

    trip = db.execute("SELECT version, day FROM trips WHERE id=?", (sup["trip"],)).fetchone()
    updated_sup = db.execute(
        "SELECT * FROM supplier_orders WHERE supplier_order_id=?",
        (order_id,),
    ).fetchone()
    run = secrets.token_hex(6)
    reconcile_from_supplier(
        db,
        trip_id=sup["trip"],
        version=trip["version"],
        run=run,
        day=trip["day"],
        item=json.loads(order["item"]),
        supplier_row=updated_sup,
        ontology=ontology,
    )
    return True, 200, {
        "accepted": True,
        "deduplicated": current_status == new_status,
        "event_id": event_id,
        "status": new_status,
        "receipt": effective_receipt,
    }
