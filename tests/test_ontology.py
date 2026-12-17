"""Tests for the Declarative Business Ontology:
1. Schema export, cross-domain hard transfer caps (max_walk), and multi-objective ranking.
2. On-demand subset activation (e.g., day-trip with only ticket + meal, skipping hotel).
3. Zero-core-code-change extensibility: dynamically registering Car Rental (span_utility that
   switches spatial transfers from walk -> drive) and Boat Charter (timed_slot alternative)
   and running full LangGraph multi-agent search, scheduling, booking, and monitoring.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from tests.mock_llm import MockTravelChatModel
from travel.app import make_app
from travel.monitor import make_monitor
from travel.ontology import (
     ZONE,
    DomainRelation,
    DomainSpec,
    LocationNode,
    MultiUnitGuardianPricing,
    ResourceSpec,
    SpatialLink,
    build_default_ontology,
)


class OntologyArchitectureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "ontology.sqlite3"
        self.llm = MockTravelChatModel(io_delay_seconds=0.0)
        self.day = str(datetime.now(ZONE).date() + timedelta(days=10))

    def test_ontology_endpoint_and_hard_walk_cap_and_objectives(self):
        with TestClient(make_app(self.db, llm=self.llm)) as client:
            schema = client.get("/api/ontology").json()
            self.assertEqual([d["kind"] for d in schema["domains"]], ["ticket", "meal", "hotel"])
            self.assertTrue(len(schema["locations"]) >= 5)
            self.assertTrue(len(schema["relations"]) >= 4)
            self.assertEqual([o["id"] for o in schema["objectives"]], ["walk", "price", "time"])

            client.get("/api/session")
            # Hard walk constraint max_walk=15 filters out the 30-min cheap combo, keeping 11-min combo.
            trip = client.post(
                "/api/trips",
                json={
                    "day": self.day,
                    "adults": 2,
                    "ages": [7, 9],
                    "budget": 2000,
                    "max_walk": 15,
                },
            ).json()
            self.assertTrue(all(p["walk"] <= 15 for p in trip["plans"]))
            self.assertTrue(any("超过最大接驳时间限制" in r for r in trip["reasons"]))

    def test_on_demand_subset_activation_without_hotel(self):
        app = make_app(self.db, llm=self.llm)
        mon = make_monitor(self.db)
        with (
            TestClient(app) as client,
            TestClient(mon, base_url="http://127.0.0.1", client=("127.0.0.1", 44100)) as monitor,
        ):
            client.get("/api/session")
            # User activates only ticket + meal via conversational intake ("不住酒店")
            trip = client.post(
                "/api/chat",
                json={
                    "text": f"两大两小，孩子7岁和9岁，{self.day}去，预算600元，不住酒店，少走路"
                },
            ).json()
            self.assertEqual(trip["active_domains"], ["ticket", "meal"])
            self.assertEqual([t["kind"] for t in trip["trace"]], ["ticket", "meal"])
            self.assertTrue(trip["plans"])
            best = trip["plans"][0]
            self.assertEqual([i["kind"] for i in best["items"]], ["ticket", "meal"])
            self.assertEqual(best["walks"], [5])  # Dock -> Tea House only

            # Confirming the 2 active items completes the trip (no hardcoded confirmed==3!).
            booked = client.post(
                f"/api/trips/{trip['id']}/confirm",
                json={
                    "version": trip["version"],
                    "plan_id": best["id"],
                    "items": ["ticket", "meal"],
                    "confirmed": True,
                },
            ).json()
            self.assertEqual(booked["stage"], "completed")
            self.assertEqual(len(client.get("/api/calendar").json()), 2)
            self.assertEqual(monitor.get(f"/api/trips/{trip['id']}").json()["status"], "complete")

    def test_plug_and_play_car_rental_and_boat_charter_zero_core_edits(self):
        # Build an isolated ontology extending the base model with Car Rental + Private Boat Charter!
        ont = build_default_ontology()
        ont.register_location(
            LocationNode(id="湖滨租车中心", category="mobility_hub", description="景区新能源自驾取还车点")
        )
        # Register driving edges (much faster than walking between distant venues!)
        for a, b, drive_mins in (
            ("湖滨码头", "巷里小馆", 5),
            ("巷里小馆", "南巷客栈", 4),
            ("湖滨码头", "湖滨茶楼", 3),
            ("湖滨茶楼", "湖畔山居", 3),
        ):
            ont.register_spatial_link(SpatialLink(origin=a, destination=b, mode="drive", minutes=drive_mins))

        ont.register_domain(
            DomainSpec(
                kind="car_rental",
                label="景区租车",
                provider="sim-car",
                temporal_role="span_utility",
                default_active=False,
                provides_transfer_mode="drive",
                terms="取车前 4 小时可免费取消",
                keywords=("租车", "自驾", "用车"),
                invalidation_keys=("day", "party_count", "adults"),
                filter_dimensions=("single_unit",),
                relaxation_hint="可增加持证成人或更换车型",
                agent_instructions="调用只读工具查询满足全团载客量与成人驾驶员数量的租车方案。",
                resources=(
                    ResourceSpec(
                        resource="suv-5",
                        name="西湖自驾 · 5座新能源SUV",
                        location="湖滨租车中心",
                        start=480,   # 08:00 pickup
                        end=2040,    # next day 10:00 return
                        base_stock=6,
                        pricing=MultiUnitGuardianPricing(
                            unit_capacity=5,
                            unit_price=260,
                            duration_units=1,
                            unit_label="辆",
                            duration_label="天",
                            require_adult_per_unit=True,
                        ),
                    ),
                ),
            )
        )

        ont.register_domain(
            DomainSpec(
                kind="boat_charter",
                label="私享包船",
                provider="sim-charter",
                temporal_role="timed_slot",
                default_active=False,
                terms="开航前 6 小时可免费取消",
                keywords=("租船", "包船", "摇橹船"),
                invalidation_keys=("day", "party_count", "adults", "allow_pm"),
                filter_dimensions=("slot",),
                relaxation_hint="可改订公共游船或调整出发时段",
                agent_instructions="优先查询上午包船（slot='am'），允许下午时一并查询下午包船（slot='pm'）。",
                resources=(
                    ResourceSpec(
                        resource="charter-am",
                        name="西湖手划摇橹船 · 私享包船",
                        location="湖滨码头",
                        start=570,  # 09:30 - 11:00
                        end=660,
                        base_stock=5,
                        slot="am",
                        pricing=MultiUnitGuardianPricing(
                            unit_capacity=6,
                            unit_price=360,
                            duration_units=1,
                            unit_label="艘",
                            duration_label="次",
                            require_adult_per_unit=True,
                        ),
                    ),
                ),
            )
        )
        ont.register_relation(
            DomainRelation(
                source="car_rental",
                target="meal",
                relation="PROVIDES_MOBILITY_FOR",
                description="租车激活后，跨地点移动自动切换为 drive 驾车路网耗时",
            )
        )
        ont.register_relation(
            DomainRelation(
                source="boat_charter",
                target="ticket",
                relation="ALTERNATIVE_TO",
                description="私享包船可替代常规公共环湖游船门票",
            )
        )

        app = make_app(self.db, llm=self.llm, ontology=ont)
        mon = make_monitor(self.db, ontology=ont)
        with (
            TestClient(app) as client,
            TestClient(mon, base_url="http://127.0.0.1", client=("127.0.0.1", 44101)) as monitor,
        ):
            client.get("/api/session")
            # Activate 4 domains: car_rental + boat_charter + meal + hotel!
            trip = client.post(
                "/api/trips",
                json={
                    "day": self.day,
                    "adults": 2,
                    "ages": [7, 9],
                    "budget": 2500,
                    "priority": "price",
                    "domains": ["car_rental", "boat_charter", "meal", "hotel"],
                },
            ).json()
            self.assertEqual(len(trip["trace"]), 4)
            self.assertTrue(trip["plans"])
            cheapest = trip["plans"][0]
            # Verify car_rental switched spatial transfer mode from 'walk' (30 min) to 'drive' (5+4 = 9 min)!
            self.assertEqual(cheapest["transfer_mode"], "drive")
            self.assertEqual(cheapest["walks"], [5, 4])
            self.assertEqual(
                [i["kind"] for i in cheapest["items"]],
                ["car_rental", "boat_charter", "meal", "hotel"],
            )

            # Confirm all 4 items through the generic booking gate & monitor!
            confirmed = client.post(
                f"/api/trips/{trip['id']}/confirm",
                json={
                    "version": 1,
                    "plan_id": cheapest["id"],
                    "items": ["car_rental", "boat_charter", "meal", "hotel"],
                    "confirmed": True,
                },
            ).json()
            self.assertEqual(confirmed["stage"], "completed")
            self.assertEqual(len(client.get("/api/calendar").json()), 4)
            detail = monitor.get(f"/api/trips/{trip['id']}").json()
            self.assertEqual(detail["status"], "complete")
            self.assertEqual(len(detail["orders"]), 4)
