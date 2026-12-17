"""Automated Fault-Injection & Recovery Latency Drills (Day 2 Step 5).

Drills covered with real millisecond latency measurements & DB snapshot diffs:
1. Drill 1 — Lost Receipt & Executor Crash Recovery (`hotel_timeout` -> `pending` -> restart -> idempotent inquiry)
2. Drill 2 — In-Flight Modification Discards Delayed Stale Quote & Blocks Stale v1 Confirmation Replay
3. Drill 3 — Transactional Outbox Calendar Sync Failure & Idempotent Double Replay
4. Drill 4 — 8-Thread High-Contention Race for the Last 2 Hotel Rooms (Zero Oversell under `BEGIN IMMEDIATE`)

Can run either via `unittest` or standalone CLI (`.venv/bin/python -m tests.test_fault_drills`)
to write `evals/reports/fault_drills.json` and `evals/reports/fault_drills.md`.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.mock_llm import MockTravelChatModel
from travel.app import make_app
from travel.monitor import make_monitor
from travel.ontology import ZONE

REPORTS_DIR = Path(__file__).resolve().parents[1] / "evals" / "reports"


def _day(offset: int = 10) -> str:
    return str(datetime.now(ZONE).date() + timedelta(days=offset))


def drill_1_lost_receipt_crash_recovery() -> dict[str, Any]:
    """Hotel accepted by supplier, ack dropped -> crash executor -> restart & inquire by idempotency key."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "drill1.sqlite3"
        llm = MockTravelChatModel(io_delay_seconds=0.005)
        trip_id = ""
        # Phase 1: Submit booking where hotel ack is lost (enters 'pending')
        with TestClient(make_app(db, llm=llm)) as client1:
            client1.get("/api/session")
            trip = client1.post(
                "/api/trips",
                json={
                    "day": _day(),
                    "adults": 2,
                    "ages": [7, 9],
                    "budget": 2000,
                    "scenario": "hotel_timeout",
                },
            ).json()
            trip_id = trip["id"]
            res = client1.post(
                f"/api/trips/{trip_id}/confirm",
                json={
                    "version": 1,
                    "plan_id": trip["plans"][0]["id"],
                    "items": ["ticket", "meal", "hotel"],
                    "confirmed": True,
                },
            ).json()
            before_orders = {o["kind"]: o["status"] for o in res["orders"]}

        # Executor 1 has now exited (simulated crash). Start fresh monitor/ops instance & measure recovery!
        t0 = time.perf_counter()
        with TestClient(
            make_monitor(db), base_url="http://127.0.0.1", client=("127.0.0.1", 45101)
        ) as mon:
            inq = mon.post(
                f"/api/ops/trips/{trip_id}/orders/hotel/inquire",
                json={"operator": "drill-runner", "reason": "Drill-1 crash recovery inquiry"},
            )
            inq.raise_for_status()
            detail = mon.get(f"/api/trips/{trip_id}").json()
        recovery_ms = round((time.perf_counter() - t0) * 1000, 2)

        with sqlite3.connect(db) as conn:
            hotel_creates = conn.execute(
                "SELECT COUNT(*) FROM supplier_call_log WHERE provider='sim-hotel' AND action='create'"
            ).fetchone()[0]
            hotel_inquires = conn.execute(
                "SELECT COUNT(*) FROM supplier_call_log WHERE provider='sim-hotel' AND action='inquire'"
            ).fetchone()[0]
            sup_orders = conn.execute(
                "SELECT COUNT(*) FROM supplier_orders WHERE trip=?", (trip_id,)
            ).fetchone()[0]
            loc_confirmed = conn.execute(
                "SELECT COUNT(*) FROM orders WHERE trip=? AND status='confirmed'", (trip_id,)
            ).fetchone()[0]
            cal_count = conn.execute(
                "SELECT COUNT(*) FROM calendar WHERE trip=?", (trip_id,)
            ).fetchone()[0]
            steps = [
                r[0]
                for r in conn.execute(
                    "SELECT step FROM events WHERE trip=? ORDER BY id", (trip_id,)
                ).fetchall()
            ]

        passed = (
            before_orders == {"ticket": "confirmed", "meal": "confirmed", "hotel": "pending"}
            and hotel_creates == 1
            and hotel_inquires == 1
            and sup_orders == 3
            and loc_confirmed == 3
            and cal_count == 3
            and detail["status"] == "complete"
            and "pending" in steps
            and "inquired" in steps
        )
        return {
            "id": "DRILL-01",
            "name": "回执丢失与进程崩溃重启幂等对账恢复",
            "passed": passed,
            "recovery_ms": recovery_ms,
            "evidence": {
                "before_recovery_orders": before_orders,
                "after_recovery_status": detail["status"],
                "hotel_supplier_creates": hotel_creates,
                "hotel_supplier_inquires": hotel_inquires,
                "three_way_counts": {
                    "supplier_orders": sup_orders,
                    "local_confirmed": loc_confirmed,
                    "calendar_events": cal_count,
                },
            },
        }


def drill_2_stale_inflight_result_and_old_confirmation_replay() -> dict[str, Any]:
    """Modify party size -> discard delayed stale v1 branch payload & block v1 confirmation replay."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "drill2.sqlite3"
        app = make_app(db, llm=MockTravelChatModel(io_delay_seconds=0.005))
        t0 = time.perf_counter()
        with TestClient(app) as client:
            client.get("/api/session")
            v1 = client.post(
                "/api/trips",
                json={"day": _day(), "adults": 2, "ages": [7, 9], "budget": 2500},
            ).json()
            trip_id = v1["id"]

            # Inject a delayed stale v1 hotel result (1 room for 4 people) into checkpoint branch_results,
            # then upgrade trip to v2 with 3 adults + 2 kids = 5 people (which requires 2 lodge/inn rooms!).
            graph = app.state.runtime["graph"]
            cfg = {"configurable": {"thread_id": trip_id}}
            stale_branch = {
                "kind": "hotel",
                "plan_version": 1,  # Stale version 1!
                "round": 1,
                "candidates": [
                    {
                        "kind": "hotel",
                        "resource": "lodge",
                        "name": "STALE_V1_QUOTE",
                        "place": "湖畔山居",
                        "start": 900,
                        "end": 2100,
                        "low": 1,
                        "high": 1,
                        "due": 1,
                        "qty": 1,
                        "stock": 8,
                        "detail": "stale",
                        "terms": "stale",
                        "provider": "sim-hotel",
                    }
                ],
                "trace": {
                    "node": "酒店住宿",
                    "kind": "hotel",
                    "round": 1,
                    "count": 1,
                    "reused": False,
                    "started": 1,
                    "finished": 2,
                },
            }
            graph.update_state(cfg, {"branch_results": [stale_branch]})

            v2 = client.put(
                f"/api/trips/{trip_id}",
                json={
                    "version": 1,
                    "request": v1["request"] | {"adults": 3, "ages": [7, 9]},
                },
            ).json()

            # Replay old v1 confirmation against v2!
            stale_confirm = client.post(
                f"/api/trips/{trip_id}/confirm",
                json={
                    "version": 1,
                    "plan_id": v1["plans"][0]["id"],
                    "items": ["ticket", "meal", "hotel"],
                    "confirmed": True,
                },
            )
        recovery_ms = round((time.perf_counter() - t0) * 1000, 2)

        stale_leaked = "STALE_V1_QUOTE" in json.dumps(v2, ensure_ascii=False)
        with sqlite3.connect(db) as conn:
            creates = conn.execute(
                "SELECT COUNT(*) FROM supplier_call_log WHERE action='create'"
            ).fetchone()[0]
            orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            rejected_events = conn.execute(
                "SELECT COUNT(*) FROM events WHERE trip=? AND step='rejected'", (trip_id,)
            ).fetchone()[0]

        passed = (
            v2["version"] == 2
            and not stale_leaked
            and stale_confirm.status_code == 409
            and creates == 0
            and orders == 0
            and rejected_events == 1
        )
        return {
            "id": "DRILL-02",
            "name": "规划中途改人数丢弃延迟旧结果并拦截旧版确认回放",
            "passed": passed,
            "recovery_ms": recovery_ms,
            "evidence": {
                "active_version": v2["version"],
                "stale_v1_quote_leaked": stale_leaked,
                "old_v1_confirm_http_status": stale_confirm.status_code,
                "supplier_creates_from_stale_confirm": creates,
                "orders_created": orders,
                "rejected_audit_events": rejected_events,
            },
        }


def drill_3_calendar_outbox_failure_double_replay() -> dict[str, Any]:
    """Commit order transaction while calendar sync fails -> replay twice -> 1 unique event, 0 backlog."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "drill3.sqlite3"
        app = make_app(db, llm=MockTravelChatModel(io_delay_seconds=0.005))
        mon_app = make_monitor(db)
        with (
            TestClient(app) as client,
            TestClient(mon_app, base_url="http://127.0.0.1", client=("127.0.0.1", 45103)) as mon,
        ):
            client.get("/api/session")
            trip = client.post(
                "/api/trips",
                json={"day": _day(), "adults": 2, "ages": [7, 9], "budget": 2000},
            ).json()
            tid = trip["id"]
            client.post(
                f"/api/trips/{tid}/confirm",
                json={
                    "version": 1,
                    "plan_id": trip["plans"][0]["id"],
                    "items": ["ticket", "meal", "hotel"],
                    "confirmed": True,
                    "simulate_calendar_fail": True,
                },
            ).raise_for_status()

            missing_before = mon.get("/api/overview").json()["totals"]["missing"]
            t0 = time.perf_counter()
            r1 = mon.post(
                f"/api/ops/trips/{tid}/calendar/sync",
                json={"operator": "drill-runner", "reason": "Drill-3 outbox replay #1"},
            ).json()
            r2 = mon.post(
                f"/api/ops/trips/{tid}/calendar/sync",
                json={"operator": "drill-runner", "reason": "Drill-3 outbox replay #2"},
            ).json()
            recovery_ms = round((time.perf_counter() - t0) * 1000, 2)
            missing_after = mon.get("/api/overview").json()["totals"]["missing"]
            cal_items = client.get("/api/calendar").json()

        passed = (
            missing_before == 3
            and r1["calendar_events"] == 3
            and r2["calendar_events"] == 3
            and missing_after == 0
            and len(cal_items) == 3
            and len({c["receipt"] for c in cal_items}) == 3
        )
        return {
            "id": "DRILL-03",
            "name": "订单提交后日历同步失败与幂等双次重放清零积压",
            "passed": passed,
            "recovery_ms": recovery_ms,
            "evidence": {
                "missing_calendar_before": missing_before,
                "after_first_replay_events": r1["calendar_events"],
                "after_second_replay_events": r2["calendar_events"],
                "missing_calendar_after": missing_after,
            },
        }


def drill_4_eight_way_concurrency_last_two_rooms() -> dict[str, Any]:
    """8 concurrent threads contend for the last 2 rooms (stock=8, pre-used=6) -> zero oversell."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "drill4.sqlite3"
        app = make_app(db, llm=MockTravelChatModel(io_delay_seconds=0.0))
        day = _day(12)
        with TestClient(app) as setup_client:
            setup_client.get("/api/session")
            # Pre-occupy 6 of 8 lodge family rooms (3 adults need 1 lodge room)
            for _ in range(6):
                t = setup_client.post(
                    "/api/trips",
                    json={"day": day, "adults": 3, "ages": [], "budget": 2000},
                ).json()
                setup_client.post(
                    f"/api/trips/{t['id']}/confirm",
                    json={
                        "version": 1,
                        "plan_id": t["plans"][0]["id"],
                        "items": ["hotel"],
                        "confirmed": True,
                    },
                ).raise_for_status()

            # Prepare 8 independent user sessions each holding a valid quote for the remaining 2 rooms
            contenders: list[tuple[TestClient, dict[str, Any]]] = []
            for _ in range(8):
                c = TestClient(app)
                c.__enter__()
                c.get("/api/session")
                offer = c.post(
                    "/api/trips",
                    json={"day": day, "adults": 3, "ages": [], "budget": 2000},
                ).json()
                contenders.append((c, offer))

            try:
                t0 = time.perf_counter()

                def _attempt(pair: tuple[TestClient, dict[str, Any]]) -> int:
                    cl, tr = pair
                    return cl.post(
                        f"/api/trips/{tr['id']}/confirm",
                        json={
                            "version": 1,
                            "plan_id": tr["plans"][0]["id"],
                            "items": ["hotel"],
                            "confirmed": True,
                        },
                    ).status_code

                with ThreadPoolExecutor(max_workers=8) as pool:
                    statuses = list(pool.map(_attempt, contenders))
                contention_ms = round((time.perf_counter() - t0) * 1000, 2)
            finally:
                for c, _ in contenders:
                    c.__exit__(None, None, None)

        with sqlite3.connect(db) as conn:
            total_lodge_rooms = conn.execute(
                "SELECT COALESCE(SUM(qty),0) FROM orders WHERE day=? AND resource='lodge' AND status='confirmed'",
                (day,),
            ).fetchone()[0]
            sup_lodge_rooms = conn.execute(
                "SELECT COALESCE(SUM(qty),0) FROM supplier_orders WHERE day=? AND resource='lodge' AND status='confirmed'",
                (day,),
            ).fetchone()[0]
            cal_total = conn.execute("SELECT COUNT(*) FROM calendar").fetchone()[0]

        passed = (
            sorted(statuses) == [200, 200, 409, 409, 409, 409, 409, 409]
            and total_lodge_rooms == 8
            and sup_lodge_rooms == 8
            and cal_total == 8
        )
        return {
            "id": "DRILL-04",
            "name": "8 并发争抢最后 2 间家庭房库存（零超卖原子锁演练）",
            "passed": passed,
            "recovery_ms": contention_ms,
            "evidence": {
                "http_status_distribution": sorted(statuses),
                "final_confirmed_rooms": total_lodge_rooms,
                "room_stock_ceiling": 8,
                "oversold_rooms": max(0, total_lodge_rooms - 8),
                "calendar_events": cal_total,
            },
        }


def run_all_fault_drills() -> dict[str, Any]:
    drills = [
        drill_1_lost_receipt_crash_recovery(),
        drill_2_stale_inflight_result_and_old_confirmation_replay(),
        drill_3_calendar_outbox_failure_double_replay(),
        drill_4_eight_way_concurrency_last_two_rooms(),
    ]
    return {
        "timestamp": datetime.now(ZONE).isoformat(),
        "all_passed": all(d["passed"] for d in drills),
        "passed_count": sum(1 for d in drills if d["passed"]),
        "total_count": len(drills),
        "drills": drills,
    }


def format_drills_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 自动化故障注入与高并发恢复演练报告",
        "",
        f"- **执行时间**：`{report['timestamp']}`",
        f"- **通过率**：`{report['passed_count']}/{report['total_count']}`（全部必过断言通过：`{report['all_passed']}`）",
        "",
        "| 演练编号 | 故障注入与并发场景 | 结果 | 实测恢复/裁决耗时 | 核心对账证据 |",
        "|---|---|---|---|---|",
    ]
    for d in report["drills"]:
        ev = json.dumps(d["evidence"], ensure_ascii=False)
        lines.append(
            f"| `{d['id']}` | {d['name']} | `{'PASS' if d['passed'] else 'FAIL'}` | **`{d['recovery_ms']} ms`** | `{ev}` |"
        )
    lines.append("")
    return "\n".join(lines)


class FaultDrillsTest(unittest.TestCase):
    def test_all_four_fault_drills(self):
        report = run_all_fault_drills()
        self.assertTrue(report["all_passed"], report)
        self.assertEqual(report["passed_count"], 4)


if __name__ == "__main__":
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rep = run_all_fault_drills()
    (REPORTS_DIR / "fault_drills.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "fault_drills.md").write_text(format_drills_markdown(rep), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    raise SystemExit(0 if rep["all_passed"] else 1)
