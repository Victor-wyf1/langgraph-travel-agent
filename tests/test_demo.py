import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from travel.app import make_app
from travel.planner import ZONE
from tests.mock_llm import MockTravelChatModel


class TravelDemo(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "travel.db"
        self.llm = MockTravelChatModel()
        self.app = make_app(self.path, llm=self.llm)
        self.client = self.enterContext(TestClient(self.app))
        self.client.get("/api/session")
        self.req = {
            "day": str(datetime.now(ZONE).date() + timedelta(days=8)),
            "adults": 2,
            "ages": [7, 9],
            "budget": 2000,
        }

    def create(self, client=None, **kwargs):
        response = (client or self.client).post("/api/trips", json=self.req | kwargs)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def confirm(self, trip, kinds=("ticket", "meal", "hotel"), client=None, **kwargs):
        body = {
            "version": trip["version"],
            "plan_id": trip["plans"][0]["id"],
            "items": kinds,
            "confirmed": True,
        }
        return (client or self.client).post(f"/api/trips/{trip['id']}/confirm", json=body | kwargs)

    def edit(self, trip, **changes):
        return self.client.put(
            f"/api/trips/{trip['id']}",
            json={"version": trip["version"], "request": trip["request"] | changes},
        )

    def events(self):
        return self.client.get("/api/calendar").json()

    def test_normal_prices_overlap_and_schedule(self):
        trip = self.create()
        self.assertEqual(trip["orders"], [])
        self.assertEqual(self.events(), [])
        a, b = trip["plans"]
        self.assertEqual((a["low"], a["high"], a["due"], a["walk"]), (1098, 1178, 928, 11))
        self.assertEqual((b["low"], b["high"], b["due"], b["walk"]), (838, 894, 736, 30))
        for p in (a, b):
            for first, second, walk in zip(p["items"], p["items"][1:], p["walks"]):
                self.assertLessEqual(
                    datetime.fromisoformat(first["ends"]) + timedelta(minutes=walk),
                    datetime.fromisoformat(second["begins"]),
                )
        self.assertEqual(len(trip["trace"]), 3)
        self.assertLess(
            max(t["started"] for t in trip["trace"]), min(t["finished"] for t in trip["trace"])
        )
        self.assertTrue(any("衔接" in r for r in trip["reasons"]))

    def test_sold_out_reuses_other_domains(self):
        trip = self.edit(self.create(), scenario="sold_am").json()
        self.assertEqual(
            {t["node"] for t in trip["trace"] if t["reused"]}, {"午餐桌位", "酒店住宿"}
        )
        self.assertTrue(trip["plans"])
        for p in trip["plans"]:
            self.assertEqual(p["entry"], 810)
            self.assertEqual(p["items"][0]["kind"], "meal")
        unsatisfied = self.edit(trip, allow_pm=False).json()
        self.assertFalse(unsatisfied["plans"])
        self.assertIn("下午", "".join(unsatisfied["reasons"]))

    def test_constraints_and_intake(self):
        no_budget = self.create(budget=830)
        self.assertEqual(no_budget["plans"], [])
        self.assertIn("894", "".join(no_budget["reasons"]))
        family = self.create(adults=1, ages=[3, 8, 12])
        t = next(i for i in family["plans"][0]["items"] if i["kind"] == "ticket")
        self.assertEqual(t["due"], 175)
        self.assertFalse(any("inn" in p["id"] for p in family["plans"]))
        r = self.client.post(
            "/api/requirements/parse",
            json={"text": "两大两小，周六去，孩子7岁和9岁，预算2000元，少走路，下午也行"},
        ).json()
        self.assertEqual((r["adults"], r["kids"], r["ages"], r["budget"]), (2, 2, [7, 9], 2000))
        self.assertEqual(
            self.client.post("/api/requirements/parse", json={"text": "两大两小"}).json(),
            {"adults": 2, "kids": 2},
        )
        self.assertFalse(self.events())

    def test_intake_routes_and_uses_quoted_terms(self):
        def ask(text):
            return self.client.post("/api/intake", json={"text": text}).json()

        self.assertEqual(ask("预算1200元"), {"intent": "requirements", "fields": {"budget": 1200}})
        hotel = next(i for i in self.create()["plans"][0]["items"] if i["kind"] == "hotel")
        reply = ask("两大两小，酒店可以退吗？")
        self.assertEqual(reply["intent"], "consult")
        self.assertIn(hotel["terms"], reply["message"])
        self.assertNotIn("fields", reply)
        self.assertEqual(ask("两大两小，明天会下雨吗？")["intent"], "clarify")
        self.assertEqual(self.events(), [])

    def test_priority_comes_from_successful_bookings_in_same_session(self):
        trip = self.create(priority="price", scenario="hotel_fail")
        self.confirm(trip, ["hotel"])
        self.assertIsNone(self.client.get("/api/session").json()["last_booked_priority"])
        self.confirm(trip, ["meal"])
        self.create(priority="walk")
        self.assertEqual(self.client.get("/api/session").json()["last_booked_priority"], "price")
        with TestClient(self.app) as other:
            self.assertIsNone(other.get("/api/session").json()["last_booked_priority"])

    def test_version_expiry_and_decline(self):
        trip = self.create()
        v2 = self.edit(trip, budget=1200).json()
        self.assertEqual(self.confirm(trip).status_code, 409)
        self.assertTrue(all(t["reused"] for t in v2["trace"]))
        self.assertEqual(self.confirm(v2, confirmed=False).status_code, 422)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE trips SET expires=0 WHERE id=?", (trip["id"],))
        self.assertEqual(self.confirm(v2).status_code, 409)
        fresh = self.edit(v2).json()
        self.client.post(f"/api/trips/{fresh['id']}/decline", json={"version": fresh["version"]})
        self.assertEqual(self.confirm(fresh).status_code, 409)
        self.assertFalse(self.events())

    def test_partial_retry_and_restart(self):
        trip = self.create(scenario="hotel_fail")
        result = self.confirm(trip).json()
        statuses = {i["kind"]: i["status"] for i in result["orders"]}
        self.assertEqual(statuses, {"ticket": "confirmed", "meal": "confirmed", "hotel": "failed"})
        self.assertEqual(len(self.events()), 2)
        self.assertEqual(self.confirm(trip).json()["orders"], result["orders"])
        with TestClient(make_app(self.path, llm=self.llm)) as restored:
            restored.cookies.update(self.client.cookies)
            self.assertEqual(
                restored.get("/api/session").json()["trip"]["orders"], result["orders"]
            )
            retry = self.confirm(trip, ["hotel"], client=restored, retry_failed=True).json()
            replay = self.confirm(trip, ["hotel"], client=restored, retry_failed=True).json()
            self.assertEqual(retry["orders"], replay["orders"])
        self.assertEqual(len(self.events()), 3)
        self.assertEqual(len({e["receipt"] for e in self.events()}), 3)

    def test_item_selection_and_session_isolation(self):
        trip = self.create()
        self.confirm(trip, ["meal"])
        with TestClient(self.app) as other:
            other.get("/api/session")
            self.assertEqual(other.get(f"/api/trips/{trip['id']}").status_code, 404)
            self.assertEqual(other.get("/api/calendar").json(), [])
        self.assertEqual([e["kind"] for e in self.events()], ["meal"])
        self.assertEqual(
            self.confirm(trip, ["hotel"], plan_id=trip["plans"][1]["id"]).status_code, 409
        )

    def test_last_room_allocation(self):
        # 3 adults need 1 family room. Eight identical quotes contend for the last two rooms.
        for _ in range(6):
            self.assertEqual(
                self.confirm(self.create(adults=3, ages=[]), ["hotel"]).status_code, 200
            )
        offers = [self.create(adults=3, ages=[]) for _ in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            codes = list(pool.map(lambda t: self.confirm(t, ["hotel"]).status_code, offers))
        self.assertEqual(sorted(codes), [200, 200] + [409] * 6)
        self.assertEqual(len(self.events()), 8)
