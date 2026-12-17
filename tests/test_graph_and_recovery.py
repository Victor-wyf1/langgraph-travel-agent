"""Tests for stateful LangGraph checkpoints, clarification interrupts, local replanning,
SSE progress cursor replay, user preferences, and Section 8 fault-recovery drills.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from tests.mock_llm import MockTravelChatModel
from travel.app import make_app
from travel.catalog import ZONE
from travel.monitor import make_monitor


class GraphAndRecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "travel.sqlite3"
        self.llm = MockTravelChatModel(io_delay_seconds=0.005)
        self.app = make_app(self.db, llm=self.llm)
        self.client = self.enterContext(TestClient(self.app))
        self.monitor = self.enterContext(
            TestClient(
                make_monitor(self.db), base_url="http://127.0.0.1", client=("127.0.0.1", 43210)
            )
        )
        self.client.get("/api/session")
        self.day = str(datetime.now(ZONE).date() + timedelta(days=9))

    def test_conversational_clarification_pause_and_resume_across_restart(self):
        # 1. User gives party size + day + budget, omitting children's ages -> pauses at clarify_gate!
        r1 = self.client.post(
            "/api/chat",
            json={"text": f"两大两小，{self.day}去，预算2000元，少走路"},
        )
        self.assertEqual(r1.status_code, 201, r1.text)
        draft = r1.json()
        self.assertEqual(draft["stage"], "awaiting_clarification")
        self.assertIn("ages", draft["missing_fields"])
        self.assertEqual(draft["plans"], [])

        ckpt = self.client.get(f"/api/trips/{draft['id']}/checkpoint").json()
        self.assertEqual(ckpt["next"], ["clarify_gate"])
        self.assertEqual(ckpt["interrupt"]["type"], "clarification")

        # 2. Simulate process restart and resume the persisted SqliteSaver checkpoint with ages!
        with TestClient(make_app(self.db, llm=self.llm)) as restarted:
            restarted.cookies.update(self.client.cookies)
            r2 = restarted.post(
                f"/api/trips/{draft['id']}/resume",
                json={"text": "孩子7岁和9岁"},
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            quoted = r2.json()
            self.assertEqual(quoted["stage"], "awaiting_confirmation")
            self.assertEqual(len(quoted["plans"]), 2)
            self.assertEqual(quoted["request"]["ages"], [7, 9])

            ckpt2 = restarted.get(f"/api/trips/{draft['id']}/checkpoint").json()
            self.assertEqual(ckpt2["next"], ["decision_gate"])
            self.assertEqual(ckpt2["interrupt"]["type"], "confirmation")
            self.assertGreater(ckpt2["token_usage"]["total_tokens"], 0)

    def test_master_graph_local_replan_redispatches_only_conflicting_domain(self):
        # Force meal_agent to use an overly narrow window on round 1 so merge_and_schedule
        # exercises cross-domain authority and re-dispatches ONLY meal_agent on round 2.
        replan_llm = MockTravelChatModel(io_delay_seconds=0.0, force_narrow_meal_round1=True)
        with TestClient(make_app(self.db, llm=replan_llm)) as c:
            c.get("/api/session")
            trip = c.post(
                "/api/trips",
                json={"day": self.day, "adults": 2, "ages": [7, 9], "budget": 2000},
            ).json()
            self.assertEqual(len(trip["plans"]), 2)
            ckpt = c.get(f"/api/trips/{trip['id']}/checkpoint").json()
            self.assertEqual(ckpt["search_round"], 2)
            by_kind = {t["kind"]: t for t in trip["trace"]}
            self.assertFalse(by_kind["meal"]["reused"])
            self.assertTrue(by_kind["ticket"]["reused"])
            self.assertTrue(by_kind["hotel"]["reused"])

    def test_drill_timeout_pending_reconciled_by_idempotency_inquiry(self):
        # Drill 1: Hotel accepted by supplier, ack lost -> local 'pending', no duplicate create on recovery.
        trip = self.client.post(
            "/api/trips",
            json={
                "day": self.day,
                "adults": 2,
                "ages": [7, 9],
                "budget": 2000,
                "scenario": "hotel_timeout",
            },
        ).json()
        res = self.client.post(
            f"/api/trips/{trip['id']}/confirm",
            json={
                "version": 1,
                "plan_id": trip["plans"][0]["id"],
                "items": ["ticket", "meal", "hotel"],
                "confirmed": True,
            },
        ).json()
        statuses = {o["kind"]: o["status"] for o in res["orders"]}
        self.assertEqual(
            statuses, {"ticket": "confirmed", "meal": "confirmed", "hotel": "pending"}
        )
        ov = self.monitor.get("/api/overview").json()
        self.assertEqual(ov["totals"]["pending"], 1)
        self.assertEqual(ov["totals"]["issue_trips"], 1)

        # Operator resolves pending order via idempotency inquiry without creating a 2nd supplier order.
        inq = self.monitor.post(
            f"/api/ops/trips/{trip['id']}/orders/hotel/inquire",
            json={"operator": "oncall-dev", "reason": "超时待核实人工查单"},
        )
        self.assertEqual(inq.status_code, 200, inq.text)
        self.assertEqual(inq.json()["status"], "confirmed")

        with sqlite3.connect(self.db) as db:
            hotel_creates = db.execute(
                "SELECT COUNT(*) FROM supplier_call_log WHERE provider='sim-hotel' AND action='create'"
            ).fetchone()[0]
            hotel_sup_orders = db.execute(
                "SELECT COUNT(*) FROM supplier_orders WHERE provider='sim-hotel'"
            ).fetchone()[0]
            cal_count = db.execute(
                "SELECT COUNT(*) FROM calendar WHERE trip=?", (trip["id"],)
            ).fetchone()[0]
        self.assertEqual(hotel_creates, 1)
        self.assertEqual(hotel_sup_orders, 1)
        self.assertEqual(cal_count, 3)
        self.assertEqual(self.monitor.get("/api/overview").json()["totals"]["issue_trips"], 0)

    def test_drill_calendar_outbox_failure_and_idempotent_double_resync(self):
        # Drill 3: Order confirmed in transaction, calendar sync fails -> retry twice -> 1 unique event.
        trip = self.client.post(
            "/api/trips",
            json={"day": self.day, "adults": 2, "ages": [7, 9], "budget": 2000},
        ).json()
        self.client.post(
            f"/api/trips/{trip['id']}/confirm",
            json={
                "version": 1,
                "plan_id": trip["plans"][0]["id"],
                "items": ["ticket"],
                "confirmed": True,
                "simulate_calendar_fail": True,
            },
        ).raise_for_status()
        self.assertEqual(self.client.get("/api/calendar").json(), [])
        self.assertEqual(self.monitor.get("/api/overview").json()["totals"]["missing"], 1)

        for _ in range(2):
            sync_res = self.monitor.post(
                f"/api/ops/trips/{trip['id']}/calendar/sync",
                json={"operator": "oncall-dev", "reason": "日历积压补同步演练"},
            )
            self.assertEqual(sync_res.status_code, 200)
            self.assertEqual(sync_res.json()["calendar_events"], 1)

        self.assertEqual(len(self.client.get("/api/calendar").json()), 1)
        self.assertEqual(self.monitor.get("/api/overview").json()["totals"]["missing"], 0)

    def test_provider_circuit_breaker_and_sse_resume_and_preferences(self):
        # Toggle emergency stop-write on sim-hotel
        toggle = self.monitor.post(
            "/api/ops/providers/sim-hotel/toggle",
            json={
                "writes_disabled": True,
                "operator": "sec-ops",
                "reason": "酒店供应方接口维护停写",
            },
        )
        self.assertEqual(toggle.status_code, 200)
        trip = self.client.post(
            "/api/trips",
            json={"day": self.day, "adults": 2, "ages": [7, 9], "budget": 2000},
        ).json()
        booked = self.client.post(
            f"/api/trips/{trip['id']}/confirm",
            json={
                "version": 1,
                "plan_id": trip["plans"][0]["id"],
                "items": ["ticket", "hotel"],
                "confirmed": True,
            },
        ).json()
        statuses = {o["kind"]: o["status"] for o in booked["orders"]}
        self.assertEqual(statuses, {"ticket": "confirmed", "hotel": "failed"})

        # SSE stream cursor resumption via Last-Event-ID
        full_sse = self.client.get(f"/api/trips/{trip['id']}/stream").text
        events_list = [
            json.loads(line.removeprefix("data: "))
            for line in full_sse.splitlines()
            if line.startswith("data: ")
        ]
        self.assertGreaterEqual(len(events_list), 5)
        mid_seq = events_list[2]["seq"]
        resumed_sse = self.client.get(
            f"/api/trips/{trip['id']}/stream",
            headers={"Last-Event-ID": str(mid_seq)},
        ).text
        resumed_events = [
            json.loads(line.removeprefix("data: "))
            for line in resumed_sse.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["seq"] for e in resumed_events], [e["seq"] for e in events_list[3:]])

        # Explicit long-term preference CRUD
        self.client.put("/api/preferences", json={"priority": "price", "source": "user_settings"})
        self.assertEqual(self.client.get("/api/preferences").json()["priority"], "price")
        self.client.delete("/api/preferences")
        self.assertIsNone(self.client.get("/api/preferences").json()["priority"])
