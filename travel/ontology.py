"""Declarative Business Ontology (Object - Link - Constraint - Action) for Travel Planning.

Models spatial nodes, multi-modal transfer links, temporal roles, capacity/guardian constraints,
pricing policies, semantic invalidation dependencies, and read-only Agent tool schemas so new
business domains (e.g. car rental, private boat charter) can be plugged in without modifying
the master LangGraph topology, scheduler, booking gate, or operations monitor.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, Union
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

ZONE = ZoneInfo("Asia/Shanghai")

TemporalRole = Literal["timed_slot", "overnight_anchor", "span_utility"]
TransferMode = Literal["walk", "drive", "water"]
FilterDimension = Literal["slot", "time_window", "single_unit"]


# ---------------------------------------------------------------------------
# 1. Ontology Objects & Spatial Topology Links
# ---------------------------------------------------------------------------


class LocationNode(BaseModel):
    """Spatial entity in the scenic-area ontology."""

    id: str
    category: Literal["dock", "scenic_gate", "dining", "lodging", "mobility_hub"]
    description: str = ""


class SpatialLink(BaseModel):
    """CONNECTS_VIA relation between two LocationNodes under a specific transfer mode."""

    origin: str
    destination: str
    mode: TransferMode = "walk"
    minutes: int = Field(ge=0)
    bidirectional: bool = True


# ---------------------------------------------------------------------------
# 2. Declarative Capacity, Guardian & Pricing Constraint Policies
# ---------------------------------------------------------------------------


class AgeTieredPerPersonPricing(BaseModel):
    """Per-person ticketed pricing tiered by child age thresholds."""

    kind: Literal["age_tiered_per_person"] = "age_tiered_per_person"
    adult_price: int = Field(ge=0)
    child_price: int = Field(ge=0)
    child_min_age: int = 6
    youth_min_age: int = 12

    def evaluate(self, *, adults: int, ages: list[int]) -> dict[str, Any]:
        count = adults + len(ages)
        full = adults + sum(age >= self.youth_min_age for age in ages)
        half = sum(self.child_min_age <= age < self.youth_min_age for age in ages)
        free = count - full - half
        price = full * self.adult_price + half * self.child_price
        return {
            "eligible": count > 0,
            "qty": count,
            "low": price,
            "high": price,
            "due": price,
            "detail": (
                f"全票 {full} × ¥{self.adult_price}，"
                f"儿童票 {half} × ¥{self.child_price}，免票 {free} 位"
            ),
        }


class PartyTableDepositPricing(BaseModel):
    """Shared table/group unit pricing with per-person spend range and deductible deposit."""

    kind: Literal["party_table_deposit"] = "party_table_deposit"
    unit_capacity: int = Field(ge=1)
    low_per_person: int = Field(ge=0)
    high_per_person: int = Field(ge=0)
    deposit_cap: int = Field(ge=0)
    unit_label: str = "桌"

    def evaluate(self, *, adults: int, ages: list[int]) -> dict[str, Any]:
        party_size = adults + len(ages)
        fits = 0 < party_size <= self.unit_capacity
        low = self.low_per_person * party_size
        high = self.high_per_person * party_size
        due = min(self.deposit_cap, low)
        return {
            "eligible": fits,
            "qty": 1,
            "capacity": self.unit_capacity,
            "low": low,
            "high": high,
            "due": due,
            "detail": (
                f"1 {self.unit_label} / {party_size} 位 · "
                f"人均 ¥{self.low_per_person}–{self.high_per_person}，订金抵餐费"
            ),
        }


class MultiUnitGuardianPricing(BaseModel):
    """Multi-unit allocation (rooms, vehicles, private boats) with optional adult-per-unit rule."""

    kind: Literal["multi_unit_guardian"] = "multi_unit_guardian"
    unit_capacity: int = Field(ge=1)
    unit_price: int = Field(ge=0)
    duration_units: int = Field(default=1, ge=1)
    unit_label: str = "间"
    duration_label: str = "晚"
    require_adult_per_unit: bool = True

    def evaluate(self, *, adults: int, ages: list[int]) -> dict[str, Any]:
        count = adults + len(ages)
        units = math.ceil(count / self.unit_capacity) if count > 0 else 0
        adult_ok = (not self.require_adult_per_unit) or (units <= adults)
        total = self.unit_price * units * self.duration_units
        return {
            "eligible": count > 0 and adult_ok,
            "qty": units,
            "capacity": self.unit_capacity,
            "adult_accompanied": adult_ok,
            "low": total,
            "high": total,
            "due": total,
            "detail": (
                f"{units} {self.unit_label} × {self.duration_units} {self.duration_label} "
                f"× ¥{self.unit_price} · 每{self.unit_label}最多 {self.unit_capacity} 人"
            ),
        }


PricingPolicy = Annotated[
    Union[AgeTieredPerPersonPricing, PartyTableDepositPricing, MultiUnitGuardianPricing],
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# 3. Resource Instance & Domain Ontology Concept Definitions
# ---------------------------------------------------------------------------


class ResourceSpec(BaseModel):
    """Concrete bookable resource instance belonging to a DomainSpec and located at a LocationNode."""

    resource: str
    name: str
    location: str  # Foreign key -> LocationNode.id (LOCATED_AT relation)
    start: int     # Minutes from 00:00 Shanghai time on trip day
    end: int       # Minutes from 00:00 Shanghai time (may exceed 1440 for next-day checkout)
    base_stock: int = Field(ge=0)
    slot: str | None = None
    pricing: PricingPolicy


class DomainRelation(BaseModel):
    """Semantic link between two DomainSpecs in the ontology."""

    source: str
    target: str
    relation: Literal[
        "SPATIAL_TRANSFER_TO",     # Connects via Location topology & transfer buffer
        "NON_OVERLAPPING_WITH",    # Daytime windows cannot overlap
        "ANCHORED_AFTER",          # Must occur after preceding daytime stops
        "PROVIDES_MOBILITY_FOR",   # Switches active transfer mode (e.g. walk -> drive)
        "ALTERNATIVE_TO",          # Substitutable experience (e.g. public boat vs private charter)
    ]
    description: str = ""


class ObjectiveSpec(BaseModel):
    """Declarative cross-domain ranking objective evaluated by the master graph solver."""

    id: str
    label: str
    sort_fields: tuple[Literal["walk", "high", "low", "entry", "span"], ...]
    description: str = ""


class DomainSpec(BaseModel):
    """Ontology class definition for a travel service category (e.g. ticket, meal, hotel, car_rental)."""

    kind: str
    label: str
    provider: str
    temporal_role: TemporalRole
    default_active: bool = True
    latest_start_minute: int | None = None  # e.g. 21*60 (21:00) latest check-in for overnight_anchor
    provides_transfer_mode: TransferMode | None = None
    terms: str
    keywords: tuple[str, ...] = ()
    invalidation_keys: tuple[
        Literal["day", "party_count", "adults", "ages", "allow_pm", "sold_am"], ...
    ] = ("day", "party_count", "adults", "ages")
    filter_dimensions: tuple[FilterDimension, ...] = ()
    relaxation_hint: str
    agent_instructions: str
    resources: tuple[ResourceSpec, ...] = ()


# ---------------------------------------------------------------------------
# 4. Ontology Registry & Cross-Domain Constraint / Relation Engine
# ---------------------------------------------------------------------------


class OntologyRegistry:
    """Central registry of spatial objects, transfer links, domain concepts, and semantic relations."""

    def __init__(
        self,
        *,
        locations: list[LocationNode],
        spatial_links: list[SpatialLink],
        domains: list[DomainSpec],
        relations: list[DomainRelation] | None = None,
        objectives: list[ObjectiveSpec] | None = None,
    ) -> None:
        self._locations: dict[str, LocationNode] = {loc.id: loc for loc in locations}
        self._links: dict[tuple[str, str, TransferMode], int] = {}
        self._raw_links: list[SpatialLink] = list(spatial_links)
        for link in spatial_links:
            if link.origin not in self._locations or link.destination not in self._locations:
                raise ValueError(
                    f"空间边引用了未注册的地点节点: {link.origin} -> {link.destination}"
                )
            self._links[(link.origin, link.destination, link.mode)] = link.minutes
            if link.bidirectional:
                self._links[(link.destination, link.origin, link.mode)] = link.minutes

        self._domains: dict[str, DomainSpec] = {}
        for dom in domains:
            self.register_domain(dom)

        self._relations: list[DomainRelation] = list(relations or [])
        default_objs = objectives or [
            ObjectiveSpec(
                id="walk",
                label="少走路",
                sort_fields=("walk", "entry", "high"),
                description="按空间接驳边累计总移动时间最短优先",
            ),
            ObjectiveSpec(
                id="price",
                label="省预算",
                sort_fields=("high", "entry", "walk"),
                description="按全团全程总费用上限最低优先",
            ),
            ObjectiveSpec(
                id="time",
                label="省时间",
                sort_fields=("span", "walk", "entry", "high"),
                description="按日间活动加接驳总跨度最紧凑、早入园优先",
            ),
        ]
        self._objectives: dict[str, ObjectiveSpec] = {o.id: o for o in default_objs}

    def register_domain(self, spec: DomainSpec) -> None:
        for res in spec.resources:
            if res.location not in self._locations:
                raise ValueError(
                    f"业务本体 {spec.kind} 的资源 {res.resource} 引用了未注册地点 {res.location}"
                )
        self._domains[spec.kind] = spec

    def register_location(self, node: LocationNode) -> None:
        self._locations[node.id] = node

    def register_spatial_link(self, link: SpatialLink) -> None:
        if link.origin not in self._locations or link.destination not in self._locations:
            raise ValueError(f"未注册的地点节点: {link.origin} -> {link.destination}")
        self._raw_links.append(link)
        self._links[(link.origin, link.destination, link.mode)] = link.minutes
        if link.bidirectional:
            self._links[(link.destination, link.origin, link.mode)] = link.minutes

    def register_relation(self, rel: DomainRelation) -> None:
        self._relations.append(rel)

    def domain_ids(self) -> tuple[str, ...]:
        return tuple(self._domains.keys())

    def default_domains(self) -> list[str]:
        return [d.kind for d in self._domains.values() if d.default_active]

    def normalize_active_domains(self, requested: list[str] | None) -> list[str]:
        if not requested:
            return self.default_domains()
        seen: list[str] = []
        for k in requested:
            if k not in self._domains:
                raise ValueError(f"未知的业务本体类型: {k}")
            if k not in seen:
                seen.append(k)
        # Preserve canonical ontology registration order for deterministic plan IDs & traces.
        order_index = {k: idx for idx, k in enumerate(self._domains)}
        return sorted(seen, key=lambda k: order_index[k])

    def get_domain(self, kind: str) -> DomainSpec:
        if kind not in self._domains:
            raise KeyError(f"未注册的业务本体: {kind}")
        return self._domains[kind]

    def has_domain(self, kind: str) -> bool:
        return kind in self._domains

    def labels_map(self) -> dict[str, str]:
        return {k: d.label for k, d in self._domains.items()}

    def providers_map(self) -> dict[str, str]:
        return {k: d.provider for k, d in self._domains.items()}

    def terms_map(self) -> dict[str, str]:
        return {k: d.terms for k, d in self._domains.items()}

    def locations(self) -> list[LocationNode]:
        return list(self._locations.values())

    def relations(self) -> list[DomainRelation]:
        return list(self._relations)

    def objective_ids(self) -> tuple[str, ...]:
        return tuple(self._objectives.keys())

    def get_objective(self, obj_id: str) -> ObjectiveSpec:
        return self._objectives.get(obj_id) or next(iter(self._objectives.values()))

    def rank_key(self, obj_id: str, plan: dict[str, Any]) -> tuple[Any, ...]:
        obj = self.get_objective(obj_id)
        return tuple(plan[field] for field in obj.sort_fields)

    def transfer_minutes(
        self,
        origin: str,
        destination: str,
        mode: TransferMode = "walk",
    ) -> int | None:
        o, d = origin.strip(), destination.strip()
        if o == d:
            return 0
        mins = self._links.get((o, d, mode))
        if mins is None and mode != "walk":
            # Fallback to walk if specialized mode link isn't defined between two adjacent venues.
            mins = self._links.get((o, d, "walk"))
        return mins

    def query_domain_candidates(
        self,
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
    ) -> list[dict[str, Any]]:
        """Evaluate ontology pricing/eligibility rules and live stock for any registered domain."""
        spec = self.get_domain(kind)
        used = used or {}
        wanted_slots = set(slots) if slots is not None else None
        results: list[dict[str, Any]] = []

        for res in spec.resources:
            if wanted_slots is not None and res.slot not in wanted_slots:
                continue
            if min_start is not None and res.start < min_start:
                continue
            if max_start is not None and res.start > max_start:
                continue

            evaluated = res.pricing.evaluate(adults=adults, ages=ages)
            if prefer_single_unit and evaluated["qty"] != 1:
                continue

            stock = 0 if (res.slot == "am" and scenario == "sold_am") else res.base_stock
            remaining = max(0, stock - used.get(res.resource, 0))
            available = bool(evaluated["eligible"]) and (evaluated["qty"] <= remaining)

            cand: dict[str, Any] = {
                "kind": spec.kind,
                "resource": res.resource,
                "name": res.name,
                "place": res.location,
                "start": res.start,
                "end": res.end,
                "low": evaluated["low"],
                "high": evaluated["high"],
                "due": evaluated["due"],
                "qty": evaluated["qty"],
                "stock": stock,
                "detail": evaluated["detail"],
                "terms": spec.terms,
                "currency": "CNY",
                "provider": spec.provider,
                "temporal_role": spec.temporal_role,
                "remaining": remaining,
                "available": available,
            }
            for opt_key in ("capacity", "adult_accompanied"):
                if opt_key in evaluated:
                    cand[opt_key] = evaluated[opt_key]
            results.append(cand)
        return results

    def is_domain_reusable(
        self,
        kind: str,
        old_req: dict[str, Any],
        new_req: dict[str, Any],
    ) -> bool:
        """Check domain candidate reusability purely from its declared invalidation_keys."""
        spec = self.get_domain(kind)
        old_count = int(old_req["adults"]) + len(old_req.get("ages", []))
        new_count = int(new_req["adults"]) + len(new_req.get("ages", []))
        checks = {
            "day": old_req.get("day") == new_req.get("day"),
            "party_count": old_count == new_count,
            "adults": old_req.get("adults") == new_req.get("adults"),
            "ages": old_req.get("ages") == new_req.get("ages"),
            "allow_pm": old_req.get("allow_pm", True) == new_req.get("allow_pm", True),
            "sold_am": (old_req.get("scenario") == "sold_am")
            == (new_req.get("scenario") == "sold_am"),
        }
        return all(checks[key] for key in spec.invalidation_keys)

    def solve_combination(
        self,
        selected_items: tuple[dict[str, Any], ...],
        day: date,
    ) -> dict[str, Any] | None:
        """Generic N-domain spatial & temporal relation solver replacing the hardcoded 3-tuple."""
        if not selected_items:
            return None

        utilities: list[dict[str, Any]] = []
        timed_stops: list[dict[str, Any]] = []
        anchors: list[dict[str, Any]] = []
        active_mode: TransferMode = "walk"

        for cand in selected_items:
            spec = self.get_domain(cand["kind"])
            if spec.provides_transfer_mode:
                active_mode = spec.provides_transfer_mode
            if spec.temporal_role == "span_utility":
                utilities.append(cand)
            elif spec.temporal_role == "timed_slot":
                timed_stops.append(cand)
            elif spec.temporal_role == "overnight_anchor":
                anchors.append(cand)

        if len(anchors) > 1:
            # At most one overnight lodging anchor on a single night.
            return None

        timed_stops.sort(key=lambda item: (item["start"], item["end"]))
        transfers: list[int] = []

        # 1. Validate NON_OVERLAPPING_WITH + SPATIAL_TRANSFER_TO across all daytime timed stops.
        for prev_stop, next_stop in zip(timed_stops, timed_stops[1:]):
            t_min = self.transfer_minutes(prev_stop["place"], next_stop["place"], mode=active_mode)
            if t_min is None:
                return None
            if prev_stop["end"] + t_min > next_stop["start"]:
                return None
            transfers.append(t_min)

        # 2. Validate ANCHORED_AFTER relation for overnight lodging anchor (if active).
        anchor_start_override: int | None = None
        if anchors:
            anchor = anchors[0]
            anchor_spec = self.get_domain(anchor["kind"])
            cutoff = anchor_spec.latest_start_minute or (21 * 60)
            if timed_stops:
                last_stop = timed_stops[-1]
                t_min = self.transfer_minutes(last_stop["place"], anchor["place"], mode=active_mode)
                if t_min is None:
                    return None
                arrival = max(anchor["start"], last_stop["end"] + t_min)
                if arrival > cutoff:
                    return None
                transfers.append(t_min)
                anchor_start_override = arrival
            else:
                if anchor["start"] > cutoff:
                    return None
                anchor_start_override = anchor["start"]

        # 3. Materialize ISO timestamps in Shanghai timezone for calendar & itinerary display.
        day_origin = datetime.combine(day, datetime.min.time(), ZONE)
        ordered_raw = [*utilities, *timed_stops, *anchors]
        timed_output: list[dict[str, Any]] = []
        for item in ordered_raw:
            spec = self.get_domain(item["kind"])
            effective_start = (
                anchor_start_override
                if (spec.temporal_role == "overnight_anchor" and anchor_start_override is not None)
                else item["start"]
            )
            clean_item = {k: v for k, v in item.items() if k != "temporal_role"}
            clean_item["begins"] = (day_origin + timedelta(minutes=effective_start)).isoformat()
            clean_item["ends"] = (day_origin + timedelta(minutes=item["end"])).isoformat()
            timed_output.append(clean_item)

        # Entry time prioritizes primary ticket/activity or earliest timed stop for ranking stability.
        primary_entry = next(
            (i["start"] for i in selected_items if i["kind"] == "ticket"),
            timed_stops[0]["start"] if timed_stops else ordered_raw[0]["start"],
        )
        daytime_span = (
            (timed_stops[-1]["end"] - timed_stops[0]["start"]) + sum(transfers)
            if timed_stops
            else sum(transfers)
        )

        return {
            "id": "-".join(i["resource"] for i in selected_items),
            "items": timed_output,
            "walk": sum(transfers),
            "walks": transfers,
            "span": daytime_span,
            "transfer_mode": active_mode,
            "entry": primary_entry,
            "low": sum(i["low"] for i in timed_output),
            "high": sum(i["high"] for i in timed_output),
            "due": sum(i["due"] for i in timed_output),
        }

    def export_schema(self) -> dict[str, Any]:
        """Serialize the ontology graph (objects, spatial links, domains, semantic relations)."""
        return {
            "locations": [loc.model_dump() for loc in self._locations.values()],
            "spatial_links": [link.model_dump() for link in self._raw_links],
            "domains": [
                {
                    "kind": d.kind,
                    "label": d.label,
                    "provider": d.provider,
                    "temporal_role": d.temporal_role,
                    "default_active": d.default_active,
                    "provides_transfer_mode": d.provides_transfer_mode,
                    "invalidation_keys": list(d.invalidation_keys),
                    "filter_dimensions": list(d.filter_dimensions),
                    "terms": d.terms,
                    "keywords": list(d.keywords),
                    "resources": [
                        {
                            "resource": r.resource,
                            "name": r.name,
                            "location": r.location,
                            "start": r.start,
                            "end": r.end,
                            "slot": r.slot,
                            "pricing_kind": r.pricing.kind,
                        }
                        for r in d.resources
                    ],
                }
                for d in self._domains.values()
            ],
            "relations": [rel.model_dump() for rel in self._relations],
            "objectives": [obj.model_dump() for obj in self._objectives.values()],
        }


# ---------------------------------------------------------------------------
# 5. Default West Lake Ontology Instance (Ticket, Meal, Hotel + Locations)
# ---------------------------------------------------------------------------


def build_default_ontology() -> OntologyRegistry:
    locations = [
        LocationNode(id="湖滨码头", category="dock", description="西湖游船登船与返航码头"),
        LocationNode(id="湖滨茶楼", category="dining", description="紧邻湖滨码头的湖景茶楼餐厅"),
        LocationNode(id="巷里小馆", category="dining", description="景区南侧街巷杭帮菜小馆"),
        LocationNode(id="湖畔山居", category="lodging", description="近湖滨景区的家庭度假山居"),
        LocationNode(id="南巷客栈", category="lodging", description="近南侧街巷的高性价比精品客栈"),
    ]

    spatial_links = [
        SpatialLink(origin=a, destination=b, mode="walk", minutes=mins)
        for a, b, mins in (
            ("湖滨码头", "湖滨茶楼", 5),
            ("湖滨码头", "巷里小馆", 18),
            ("湖滨茶楼", "湖畔山居", 6),
            ("湖滨茶楼", "南巷客栈", 23),
            ("巷里小馆", "湖畔山居", 20),
            ("巷里小馆", "南巷客栈", 12),
            ("湖滨码头", "湖畔山居", 9),
            ("湖滨码头", "南巷客栈", 25),
        )
    ]

    domains = [
        DomainSpec(
            kind="ticket",
            label="游船门票",
            provider="sim-ticket",
            temporal_role="timed_slot",
            default_active=True,
            terms="出发前一日 18:00 前可免费取消",
            keywords=("游船", "船票", "门票", "坐船", "入园"),
            invalidation_keys=("day", "adults", "ages", "allow_pm", "sold_am"),
            filter_dimensions=("slot",),
            relaxation_hint="可允许下午场或更换出发日",
            agent_instructions=(
                "1. 总是优先调用查询工具检索上午场（slot='am'，09:00-11:00）余量与分票种价格。\n"
                "2. 若上午场可用但用户允许下午场（allow_pm=true），也应查询下午场（slot='pm'）供主图比较；"
                "若上午场售罄（available=false）且 allow_pm=true，必须继续查询下午场（slot='pm'）。\n"
                "3. 若 allow_pm=false，严禁采用下午场，查完上午场后直接总结库存状态。"
            ),
            resources=(
                ResourceSpec(
                    resource="boat-am",
                    name="三潭印月 · 环湖游船",
                    location="湖滨码头",
                    start=540,
                    end=660,
                    base_stock=48,
                    slot="am",
                    pricing=AgeTieredPerPersonPricing(adult_price=70, child_price=35),
                ),
                ResourceSpec(
                    resource="boat-pm",
                    name="三潭印月 · 环湖游船",
                    location="湖滨码头",
                    start=810,
                    end=930,
                    base_stock=48,
                    slot="pm",
                    pricing=AgeTieredPerPersonPricing(adult_price=70, child_price=35),
                ),
            ),
        ),
        DomainSpec(
            kind="meal",
            label="午餐桌位",
            provider="sim-meal",
            temporal_role="timed_slot",
            default_active=True,
            terms="用餐前 2 小时可退订金",
            keywords=("午餐", "餐厅", "吃饭", "桌位", "订金", "茶楼", "餐"),
            invalidation_keys=("day", "party_count"),
            filter_dimensions=("time_window",),
            relaxation_hint="可调整人数或出发日",
            agent_instructions=(
                "1. 调用本领域餐厅桌位查询工具检索满足全团人数的桌位容量、开餐窗口、人均餐费区间与订金规则"
                "（若主图给出了时间窗口提示，按提示传 min_start/max_start；否则不传时间过滤以获取全部可用时段供主图排期）。\n"
                "2. 如有需要可调用 `get_transfer_minutes` 核实景点码头与餐厅之间的接驳时间。"
            ),
            resources=(
                ResourceSpec(
                    resource="tea",
                    name="水榭茶楼 · 湖景午餐",
                    location="湖滨茶楼",
                    start=680,
                    end=740,
                    base_stock=8,
                    pricing=PartyTableDepositPricing(
                        unit_capacity=6,
                        low_per_person=55,
                        high_per_person=75,
                        deposit_cap=50,
                    ),
                ),
                ResourceSpec(
                    resource="lane",
                    name="巷里小馆 · 杭帮午餐",
                    location="巷里小馆",
                    start=675,
                    end=735,
                    base_stock=8,
                    pricing=PartyTableDepositPricing(
                        unit_capacity=8,
                        low_per_person=38,
                        high_per_person=52,
                        deposit_cap=50,
                    ),
                ),
                ResourceSpec(
                    resource="late",
                    name="巷里小馆 · 杭帮午餐",
                    location="巷里小馆",
                    start=710,
                    end=770,
                    base_stock=8,
                    pricing=PartyTableDepositPricing(
                        unit_capacity=8,
                        low_per_person=38,
                        high_per_person=52,
                        deposit_cap=50,
                    ),
                ),
            ),
        ),
        DomainSpec(
            kind="hotel",
            label="酒店住宿",
            provider="sim-hotel",
            temporal_role="overnight_anchor",
            default_active=True,
            latest_start_minute=21 * 60,
            terms="入住前一日 18:00 前可免费取消",
            keywords=("酒店", "住宿", "住一晚", "客房", "房间", "客栈", "山居"),
            invalidation_keys=("day", "party_count", "adults"),
            filter_dimensions=("single_unit",),
            relaxation_hint="可调整房间入住人数或更换出发日",
            agent_instructions=(
                "1. 调用本领域房型查询工具（默认 prefer_single_unit=False）检索全部可容纳全团且满足每房至少一位成人陪护规则的住宿方案与剩余库存。\n"
                "2. 查询完成后总结可用房型、所需房间数与总房价。"
            ),
            resources=(
                ResourceSpec(
                    resource="lodge",
                    name="湖畔山居 · 家庭房",
                    location="湖畔山居",
                    start=900,
                    end=2100,
                    base_stock=8,
                    pricing=MultiUnitGuardianPricing(
                        unit_capacity=4,
                        unit_price=668,
                        duration_units=1,
                        unit_label="间",
                        duration_label="晚",
                        require_adult_per_unit=True,
                    ),
                ),
                ResourceSpec(
                    resource="inn",
                    name="南巷客栈 · 标准房",
                    location="南巷客栈",
                    start=900,
                    end=2100,
                    base_stock=12,
                    pricing=MultiUnitGuardianPricing(
                        unit_capacity=2,
                        unit_price=238,
                        duration_units=1,
                        unit_label="间",
                        duration_label="晚",
                        require_adult_per_unit=True,
                    ),
                ),
            ),
        ),
    ]

    relations = [
        DomainRelation(
            source="ticket",
            target="meal",
            relation="NON_OVERLAPPING_WITH",
            description="日间游船场次与午餐用餐窗口互斥，按时间先后排列",
        ),
        DomainRelation(
            source="ticket",
            target="meal",
            relation="SPATIAL_TRANSFER_TO",
            description="游船码头与餐厅之间必须留足空间接驳边（CONNECTS_VIA）定义的移动缓冲时间",
        ),
        DomainRelation(
            source="hotel",
            target="ticket",
            relation="ANCHORED_AFTER",
            description="过夜住宿作为当日收尾锚点，在日间最后一项活动结束并完成空间接驳后办理入住",
        ),
        DomainRelation(
            source="hotel",
            target="meal",
            relation="ANCHORED_AFTER",
            description="过夜住宿在午餐/日间行程结束后按空间接驳边衔接，且最晚入住不晚于 21:00",
        ),
    ]

    return OntologyRegistry(
        locations=locations,
        spatial_links=spatial_links,
        domains=domains,
        relations=relations,
    )


DEFAULT_ONTOLOGY = build_default_ontology()
