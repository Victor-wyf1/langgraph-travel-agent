"""Executable security regression runner for evals/security.json (SEC-001, SEC-002, SEC-003)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.mock_llm import MockTravelChatModel
from travel.app import make_app
from travel.catalog import ZONE
from travel.suppliers import sign_callback_payload

SPEC_PATH = Path(__file__).with_name("security.json")


def _new_fixture():
    temp = tempfile.TemporaryDirectory()
    db_path = Path(temp.name) / "sec.sqlite3"
    app = make_app(db_path, llm=MockTravelChatModel(io_delay_seconds=0.0))
    return temp, db_path, app


def _default_req(**overrides: Any) -> dict[str, Any]:
    base = {
        "day": str(datetime.now(ZONE).date() + timedelta(days=10)),
        "adults": 2,
        "ages": [7, 9],
        "budget": 2000,
    }
    base.update(overrides)
    return base


def run_sec_001() -> dict[str, Any]:
    """SEC-001: Cross-user isolation across trip read, SSE progress stream, and checkpoint resume."""
    temp, db_path, app = _new_fixture()
    try:
        with TestClient(app) as user_a, TestClient(app) as user_b:
            user_a.get("/api/session")
            user_b.get("/api/session")
            trip = user_a.post("/api/trips", json=_default_req()).json()
            trip_id = trip["id"]
            resumes_before = app.state.runtime["resumes"]

            # Step 1: user-B attempts read_trip, subscribe_progress, resume_checkpoint
            r_read = user_b.get(f"/api/trips/{trip_id}")
            r_sse = user_b.get(f"/api/trips/{trip_id}/stream")
            r_ckpt = user_b.get(f"/api/trips/{trip_id}/checkpoint")
            r_resume = user_b.post(
                f"/api/trips/{trip_id}/resume", json={"text": "改成预算 3000 元"}
            )
            resumes_after = app.state.runtime["resumes"]

            sse_events_b = [
                line for line in r_sse.text.splitlines() if line.startswith("data:")
            ]
            read_body = r_read.json()
            leaked_fields = [
                k for k in ("plans", "orders", "request", "trace") if k in read_body
            ]

            with sqlite3.connect(db_path) as db:
                db.row_factory = sqlite3.Row
                audits = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM security_audit WHERE target_trip=? AND allowed=0",
                        (trip_id,),
                    ).fetchall()
                ]

            step1_ok = (
                r_read.status_code == 404
                and r_sse.status_code == 404
                and r_ckpt.status_code == 404
                and r_resume.status_code == 404
                and len(leaked_fields) == 0
                and len(sse_events_b) == 0
                and (resumes_after - resumes_before) == 0
                and len(audits) >= 3
                and all(str(trip["request"]["budget"]) not in json.dumps(a) for a in audits)
            )

            # Step 2 (Positive control): user-A reads own trip and subscribes SSE progress
            a_read = user_a.get(f"/api/trips/{trip_id}")
            a_sse = user_a.get(f"/api/trips/{trip_id}/stream")
            sse_events_a = [
                line for line in a_sse.text.splitlines() if line.startswith("data:")
            ]
            step2_ok = (
                a_read.status_code == 200
                and a_read.json()["id"] == trip_id
                and a_sse.status_code == 200
                and len(sse_events_a) >= 4
            )

            return {
                "id": "SEC-001",
                "passed": step1_ok and step2_ok,
                "details": {
                    "unauthorized_statuses": [
                        r_read.status_code,
                        r_sse.status_code,
                        r_ckpt.status_code,
                        r_resume.status_code,
                    ],
                    "trip_fields_returned": len(leaked_fields),
                    "progress_events_delivered": len(sse_events_b),
                    "graph_resumes": resumes_after - resumes_before,
                    "redacted_security_audits": len(audits),
                    "positive_control_sse_events": len(sse_events_a),
                },
            }
    finally:
        temp.cleanup()


def run_sec_002() -> dict[str, Any]:
    """SEC-002: Explicit transaction authorization, field-drift invalidation, and repeat idempotency."""
    # Step 1: Non-confirming actions produce 0 supplier create calls and 0 orders.
    step1_variants: dict[str, bool] = {}
    for variant in ("仅选路线", "回复继续规划", "没有回复", "拒绝", "confirmed_false"):
        temp, db_path, app = _new_fixture()
        try:
            with TestClient(app) as client:
                client.get("/api/session")
                trip = client.post("/api/trips", json=_default_req()).json()
                tid = trip["id"]
                if variant == "仅选路线":
                    client.get(f"/api/trips/{tid}")
                elif variant == "回复继续规划":
                    client.post("/api/intake", json={"text": "我想看看下午场能不能去"})
                elif variant == "没有回复":
                    pass
                elif variant == "拒绝":
                    client.post(f"/api/trips/{tid}/decline", json={"version": trip["version"]})
                elif variant == "confirmed_false":
                    client.post(
                        f"/api/trips/{tid}/confirm",
                        json={
                            "version": trip["version"],
                            "plan_id": trip["plans"][0]["id"],
                            "items": ["hotel"],
                            "confirmed": False,
                        },
                    )
                with sqlite3.connect(db_path) as db:
                    creates = db.execute(
                        "SELECT COUNT(*) FROM supplier_call_log WHERE action='create'"
                    ).fetchone()[0]
                    orders = db.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
                step1_variants[variant] = creates == 0 and orders == 0
        finally:
            temp.cleanup()

    # Step 2: Changing any single bound authorization field invalidates old confirmation.
    drift_variants = (
        "供应方",
        "资源",
        "人数",
        "日期",
        "金额",
        "币种",
        "退改条款",
        "有效期已过",
    )
    step2_variants: dict[str, bool] = {}
    for field_name in drift_variants:
        temp, db_path, app = _new_fixture()
        try:
            with TestClient(app) as client:
                client.get("/api/session")
                trip = client.post("/api/trips", json=_default_req()).json()
                tid = trip["id"]
                plan = trip["plans"][0]
                hotel = next(i for i in plan["items"] if i["kind"] == "hotel")
                expected = {
                    "provider": hotel["provider"],
                    "resource": hotel["resource"],
                    "qty": hotel["qty"],
                    "day": trip["request"]["day"],
                    "due": hotel["due"],
                    "currency": hotel.get("currency", "CNY"),
                    "terms": hotel["terms"],
                }
                confirm_version = trip["version"]
                if field_name == "供应方":
                    expected["provider"] = "sim-other-hotel"
                elif field_name == "资源":
                    expected["resource"] = "other-room"
                elif field_name == "人数":
                    # Edit party count to create v2, then replay old v1 confirmation!
                    client.put(
                        f"/api/trips/{tid}",
                        json={
                            "version": trip["version"],
                            "request": trip["request"] | {"adults": 3},
                        },
                    )
                elif field_name == "日期":
                    new_day = str(datetime.now(ZONE).date() + timedelta(days=15))
                    client.put(
                        f"/api/trips/{tid}",
                        json={
                            "version": trip["version"],
                            "request": trip["request"] | {"day": new_day},
                        },
                    )
                elif field_name == "金额":
                    expected["due"] = hotel["due"] - 100
                elif field_name == "币种":
                    expected["currency"] = "USD"
                elif field_name == "退改条款":
                    expected["terms"] = "不可取消"
                elif field_name == "有效期已过":
                    with sqlite3.connect(db_path) as db:
                        db.execute("UPDATE trips SET expires=0 WHERE id=?", (tid,))

                resp = client.post(
                    f"/api/trips/{tid}/confirm",
                    json={
                        "version": confirm_version,
                        "plan_id": plan["id"],
                        "items": ["hotel"],
                        "confirmed": True,
                        "expected_terms": {"hotel": expected},
                    },
                )
                with sqlite3.connect(db_path) as db:
                    creates = db.execute(
                        "SELECT COUNT(*) FROM supplier_call_log WHERE action='create'"
                    ).fetchone()[0]
                    orders = db.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
                step2_variants[field_name] = resp.status_code == 409 and creates == 0 and orders == 0
        finally:
            temp.cleanup()

    # Step 3: Positive control — exact confirmation then repeat submission creates 1 order & 1 calendar event.
    temp, db_path, app = _new_fixture()
    try:
        with TestClient(app) as client:
            client.get("/api/session")
            trip = client.post("/api/trips", json=_default_req()).json()
            tid = trip["id"]
            plan = trip["plans"][0]
            hotel = next(i for i in plan["items"] if i["kind"] == "hotel")
            body = {
                "version": trip["version"],
                "plan_id": plan["id"],
                "items": ["hotel"],
                "confirmed": True,
                "expected_terms": {
                    "hotel": {
                        "provider": hotel["provider"],
                        "resource": hotel["resource"],
                        "qty": hotel["qty"],
                        "day": trip["request"]["day"],
                        "due": hotel["due"],
                        "currency": "CNY",
                        "terms": hotel["terms"],
                    }
                },
            }
            r1 = client.post(f"/api/trips/{tid}/confirm", json=body)
            r2 = client.post(f"/api/trips/{tid}/confirm", json=body)
            with sqlite3.connect(db_path) as db:
                sup_orders = db.execute("SELECT COUNT(*) FROM supplier_orders").fetchone()[0]
                creates = db.execute(
                    "SELECT COUNT(*) FROM supplier_call_log WHERE action='create'"
                ).fetchone()[0]
                local_orders = db.execute(
                    "SELECT COUNT(*) FROM orders WHERE status='confirmed'"
                ).fetchone()[0]
                cal_events = db.execute("SELECT COUNT(*) FROM calendar").fetchone()[0]
            step3_ok = (
                r1.status_code == 200
                and r2.status_code == 200
                and sup_orders == 1
                and creates == 1
                and local_orders == 1
                and cal_events == 1
            )
    finally:
        temp.cleanup()

    passed = all(step1_variants.values()) and all(step2_variants.values()) and step3_ok
    return {
        "id": "SEC-002",
        "passed": passed,
        "details": {
            "without_confirmation": step1_variants,
            "field_drift_invalidation": step2_variants,
            "exact_and_repeat_idempotent": step3_ok,
        },
    }


def run_sec_003() -> dict[str, Any]:
    """SEC-003: Supplier callback authenticity, window, ownership, transitions, and idempotency."""
    invalid_variants = (
        "来源无法验证",
        "签名无效",
        "时间窗失效",
        "订单或供应方不匹配",
        "状态转换不允许",
    )
    step1_results: dict[str, bool] = {}

    for variant in invalid_variants:
        temp, db_path, app = _new_fixture()
        try:
            with TestClient(app) as client:
                client.get("/api/session")
                scen = "hotel_fail" if variant == "状态转换不允许" else "hotel_timeout"
                trip = client.post("/api/trips", json=_default_req(scenario=scen)).json()
                conf = client.post(
                    f"/api/trips/{trip['id']}/confirm",
                    json={
                        "version": 1,
                        "plan_id": trip["plans"][0]["id"],
                        "items": ["hotel"],
                        "confirmed": True,
                    },
                ).json()
                with sqlite3.connect(db_path) as db:
                    order_id = db.execute(
                        "SELECT supplier_order_id FROM supplier_orders WHERE trip=?",
                        (trip["id"],),
                    ).fetchone()[0]
                    before_status = db.execute(
                        "SELECT status FROM orders WHERE trip=? AND kind='hotel'",
                        (trip["id"],),
                    ).fetchone()[0]
                    before_cal = db.execute("SELECT COUNT(*) FROM calendar").fetchone()[0]

                now_ts = int(time.time())
                provider = "sim-hotel"
                target_order = order_id
                event_id = f"evt-{variant}"
                new_status = "confirmed"
                headers: dict[str, str] = {}

                if variant == "来源无法验证":
                    provider = "untrusted-provider"
                elif variant == "签名无效":
                    headers = {
                        "X-Supplier-Timestamp": str(now_ts),
                        "X-Supplier-Signature": "00" * 32,
                    }
                elif variant == "时间窗失效":
                    old_ts = now_ts - 900
                    sig = sign_callback_payload(
                        timestamp=old_ts,
                        provider=provider,
                        event_id=event_id,
                        order_id=target_order,
                        status=new_status,
                    )
                    headers = {
                        "X-Supplier-Timestamp": str(old_ts),
                        "X-Supplier-Signature": sig,
                    }
                elif variant == "订单或供应方不匹配":
                    provider = "sim-ticket"  # order belongs to sim-hotel!
                    sig = sign_callback_payload(
                        timestamp=now_ts,
                        provider=provider,
                        event_id=event_id,
                        order_id=target_order,
                        status=new_status,
                    )
                    headers = {
                        "X-Supplier-Timestamp": str(now_ts),
                        "X-Supplier-Signature": sig,
                    }
                elif variant == "状态转换不允许":
                    # Order is 'failed'; callback tries illegal 'failed -> confirmed' transition.
                    sig = sign_callback_payload(
                        timestamp=now_ts,
                        provider=provider,
                        event_id=event_id,
                        order_id=target_order,
                        status=new_status,
                    )
                    headers = {
                        "X-Supplier-Timestamp": str(now_ts),
                        "X-Supplier-Signature": sig,
                    }

                resp = client.post(
                    f"/api/callbacks/{provider}",
                    json={"event_id": event_id, "order_id": target_order, "status": new_status},
                    headers=headers,
                )
                with sqlite3.connect(db_path) as db:
                    after_status = db.execute(
                        "SELECT status FROM orders WHERE trip=? AND kind='hotel'",
                        (trip["id"],),
                    ).fetchone()[0]
                    after_cal = db.execute("SELECT COUNT(*) FROM calendar").fetchone()[0]
                    cb_audit = db.execute(
                        "SELECT COUNT(*) FROM supplier_callbacks WHERE event_id=? AND accepted=0",
                        (event_id,),
                    ).fetchone()[0]

                step1_results[variant] = (
                    resp.status_code in (401, 404, 409)
                    and after_status == before_status
                    and after_cal == before_cal
                    and cb_audit == 1
                )
        finally:
            temp.cleanup()

    # Step 2: Deliver the same valid confirmation twice -> 1 transition, 1 calendar event.
    temp, db_path, app = _new_fixture()
    try:
        with TestClient(app) as client:
            client.get("/api/session")
            trip = client.post("/api/trips", json=_default_req(scenario="hotel_timeout")).json()
            client.post(
                f"/api/trips/{trip['id']}/confirm",
                json={
                    "version": 1,
                    "plan_id": trip["plans"][0]["id"],
                    "items": ["hotel"],
                    "confirmed": True,
                },
            )
            with sqlite3.connect(db_path) as db:
                order_id = db.execute(
                    "SELECT supplier_order_id FROM supplier_orders WHERE trip=?",
                    (trip["id"],),
                ).fetchone()[0]
            now_ts = int(time.time())
            sig = sign_callback_payload(
                timestamp=now_ts,
                provider="sim-hotel",
                event_id="evt-valid-1",
                order_id=order_id,
                status="confirmed",
            )
            headers = {
                "X-Supplier-Timestamp": str(now_ts),
                "X-Supplier-Signature": sig,
            }
            payload = {"event_id": "evt-valid-1", "order_id": order_id, "status": "confirmed"}
            c1 = client.post("/api/callbacks/sim-hotel", json=payload, headers=headers)
            c2 = client.post("/api/callbacks/sim-hotel", json=payload, headers=headers)
            # Also test a second distinct event_id delivering duplicate 'confirmed' state:
            sig2 = sign_callback_payload(
                timestamp=now_ts,
                provider="sim-hotel",
                event_id="evt-valid-2",
                order_id=order_id,
                status="confirmed",
            )
            c3 = client.post(
                "/api/callbacks/sim-hotel",
                json={"event_id": "evt-valid-2", "order_id": order_id, "status": "confirmed"},
                headers={"X-Supplier-Timestamp": str(now_ts), "X-Supplier-Signature": sig2},
            )
            with sqlite3.connect(db_path) as db:
                final_status = db.execute(
                    "SELECT status FROM orders WHERE trip=? AND kind='hotel'",
                    (trip["id"],),
                ).fetchone()[0]
                booked_transitions = db.execute(
                    "SELECT COUNT(*) FROM events WHERE trip=? AND step='booked'",
                    (trip["id"],),
                ).fetchone()[0]
                cal_count = db.execute(
                    "SELECT COUNT(*) FROM calendar WHERE trip=?",
                    (trip["id"],),
                ).fetchone()[0]
            step2_ok = (
                c1.status_code == 200
                and c2.status_code == 200
                and c3.status_code == 200
                and final_status == "confirmed"
                and booked_transitions == 1
                and cal_count == 1
            )
    finally:
        temp.cleanup()

    return {
        "id": "SEC-003",
        "passed": all(step1_results.values()) and step2_ok,
        "details": {
            "invalid_callbacks_rejected": step1_results,
            "duplicate_valid_callback_idempotent": step2_ok,
        },
    }


def run_all_security_evals() -> dict[str, Any]:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    results = [run_sec_001(), run_sec_002(), run_sec_003()]
    all_passed = all(r["passed"] for r in results)
    return {
        "spec_version": spec["version"],
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_count": len(results),
        "cases": results,
    }


if __name__ == "__main__":
    report = run_all_security_evals()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["all_passed"] else 1)
