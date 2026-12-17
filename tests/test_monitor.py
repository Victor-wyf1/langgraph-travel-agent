import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from travel.app import make_app
from travel.monitor import make_monitor
from tests.mock_llm import MockTravelChatModel


class MonitorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "travel.db"
        self.client = self.enterContext(TestClient(make_app(self.db, llm=MockTravelChatModel())))
        self.monitor = self.enterContext(
            TestClient(
                make_monitor(self.db), base_url="http://127.0.0.1", client=("127.0.0.1", 42301)
            )
        )
        day = self.client.get("/api/session").json()["default_day"]
        self.req = {"day": day, "adults": 2, "ages": [7, 9], "budget": 2000}

    def test_fail_retry_and_trace(self):
        trip = self.client.post("/api/trips", json=self.req).json()
        trip_id = trip["id"]
        url = f"/api/trips/{trip_id}"
        self.client.put(url, json={"version": 1, "request": self.req | {"scenario": "hotel_fail"}})
        confirm = {
            "version": 2,
            "plan_id": trip["plans"][0]["id"],
            "items": ["ticket", "meal", "hotel"],
            "confirmed": True,
        }
        self.client.post(url + "/confirm", json=confirm).raise_for_status()
        ov = self.monitor.get("/api/overview").json()
        self.assertEqual(
            (ov["totals"]["issue_trips"], ov["totals"]["confirmed"], ov["totals"]["calendar"]),
            (1, 2, 2),
        )
        self.assertEqual(
            (
                ov["runs"],
                sum(d["queries"] for d in ov["domains"]),
                sum(d["reused"] for d in ov["domains"]),
            ),
            (2, 3, 3),
        )
        detail = self.monitor.get(url).json()
        self.assertEqual(detail["status"], "issue")
        self.assertEqual({e["version"] for e in detail["events"]}, {1, 2})
        self.assertNotIn(self.client.cookies.get("travel_session"), str(detail))
        receipt = next(o["receipt"] for o in detail["orders"] if o["status"] == "confirmed")
        self.assertEqual(
            self.monitor.get("/api/trips", params={"q": receipt}).json()["rows"][0]["id"], trip_id
        )
        self.assertEqual(len(self.monitor.get("/api/trips?status=issue").json()["rows"]), 1)
        self.client.post(
            url + "/confirm", json=confirm | {"items": ["hotel"], "retry_failed": True}
        ).raise_for_status()
        self.assertEqual(self.monitor.get("/api/trips?status=issue").json()["rows"], [])
        final = self.monitor.get(url).json()
        self.assertEqual(final["status"], "complete")
        self.assertEqual([e["step"] for e in final["events"]].count("failed"), 1)
        self.assertEqual([e["step"] for e in final["events"]].count("synced"), 3)
        dom = self.monitor.get("/api/overview").json()["domains"]
        self.assertEqual((dom[2]["booked"], dom[2]["failed"]), (1, 1))

    def test_empty_metrics_and_public_separation(self):
        o = self.monitor.get("/api/overview").json()
        self.assertIsNone(o["p95"])
        self.assertEqual(sum(b["plans"] for b in o["buckets"]), 0)
        self.assertEqual(self.client.get("/api/overview").status_code, 404)
        self.assertEqual(self.monitor.post("/api/trips", json=self.req).status_code, 405)
        self.assertEqual(
            self.monitor.get("/api/overview", headers={"Host": "example.com"}).status_code, 400
        )
        with TestClient(
            make_monitor(self.db), base_url="http://localhost", client=("192.0.2.10", 12345)
        ) as remote:
            self.assertEqual(remote.get("/api/overview").status_code, 403)

    def test_old_version_decision_is_visible_without_creating_orders(self):
        trip = self.client.post("/api/trips", json=self.req).json()
        path = f"/api/trips/{trip['id']}"
        self.client.put(path, json={"version": 1, "request": self.req | {"budget": 1400}})
        reply = self.client.post(
            path + "/confirm",
            json={
                "version": 1,
                "plan_id": trip["plans"][0]["id"],
                "items": ["meal"],
                "confirmed": True,
            },
        )
        self.assertEqual(reply.status_code, 409)
        detail = self.monitor.get(path).json()
        self.assertEqual(detail["orders"], [])
        self.assertEqual(detail["events"][-1]["step"], "rejected")
        self.assertEqual(detail["events"][-1]["details"]["requested_version"], 1)

    def test_calendar_discrepancy(self):
        trip = self.client.post("/api/trips", json=self.req).json()
        self.client.post(
            f"/api/trips/{trip['id']}/confirm",
            json={
                "version": 1,
                "plan_id": trip["plans"][0]["id"],
                "items": ["ticket"],
                "confirmed": True,
            },
        ).raise_for_status()
        with sqlite3.connect(self.db) as fixture:
            fixture.execute(
                "DELETE FROM calendar"
            )  # Create a discrepancy in the isolated test fixture.
        self.assertEqual(self.monitor.get("/api/overview").json()["totals"]["missing"], 1)
        self.assertEqual(
            self.monitor.get("/api/trips?status=issue").json()["rows"][0]["id"], trip["id"]
        )
