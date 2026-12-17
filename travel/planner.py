"""Ontology-driven trip request validation, semantic candidate reuse, and N-domain schedule solver."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from itertools import product
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from .ontology import DEFAULT_ONTOLOGY, ZONE, OntologyRegistry

KINDS = DEFAULT_ONTOLOGY.domain_ids()
LABELS = DEFAULT_ONTOLOGY.labels_map()


class Request(BaseModel):
    day: date
    adults: int = Field(ge=1, le=8)
    ages: list[Annotated[int, Field(ge=0, le=17)]] = Field(max_length=7)
    budget: int = Field(ge=1, le=50000)
    allow_pm: bool = True
    priority: Literal["walk", "price", "time"] = "walk"
    max_walk: int | None = Field(default=None, ge=0, le=600)
    domains: list[str] | None = None
    scenario: Literal["normal", "sold_am", "hotel_fail", "hotel_timeout"] = "normal"

    @model_validator(mode="after")
    def supported(self):
        today = datetime.now(ZONE).date()
        if not today < self.day <= today + timedelta(days=365):
            raise ValueError("请选择上海时间明天起一年内的出发日期")
        if self.adults + len(self.ages) > 8:
            raise ValueError("每趟行程最多支持 8 位同行人")
        if self.domains is not None and len(self.domains) == 0:
            raise ValueError("至少需要激活一个出行服务本体")
        return self

    def active_domains(self, ontology: OntologyRegistry = DEFAULT_ONTOLOGY) -> list[str]:
        return ontology.normalize_active_domains(self.domains)


def reusable_candidates(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    used: dict[str, int],
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, list[dict[str, Any]]]:
    """Determine reusable domain candidates via each DomainSpec's invalidation_keys."""
    if not previous:
        return {}
    old = previous["request"]
    if old.get("day") != current.get("day") or previous.get("used") != used:
        return {}
    prev_cands = previous.get("candidates", {})
    active = ontology.normalize_active_domains(current.get("domains"))
    reused: dict[str, list[dict[str, Any]]] = {}
    for kind in active:
        if kind in prev_cands and ontology.is_domain_reusable(kind, old, current):
            reused[kind] = prev_cands[kind]
    return reused


def combine_candidates(
    req: Request,
    candidates: dict[str, list[dict[str, Any]]],
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Solve hard spatial/temporal/budget constraints and evaluate soft ranking objectives."""
    active = req.active_domains(ontology)
    reasons: list[str] = []
    feasible: list[dict[str, Any]] = []
    over_budget: list[int] = []
    over_walk: list[int] = []
    budget_uncertain: list[dict[str, Any]] = []
    conflicts = 0

    domain_lists = [candidates.get(kind, []) for kind in active]
    if all(domain_lists):
        for combo in product(*domain_lists):
            p = ontology.solve_combination(combo, req.day)
            if p is None:
                conflicts += 1
            elif req.max_walk is not None and p["walk"] > req.max_walk:
                over_walk.append(p["walk"])
            elif p["high"] > req.budget:
                over_budget.append(p["high"])
                if p["low"] <= req.budget < p["high"]:
                    budget_uncertain.append(dict(p, budget_pending=True))
            else:
                feasible.append(p)

    for kind in active:
        if not candidates.get(kind):
            spec = ontology.get_domain(kind)
            reasons.append(f"{spec.label}无满足人数和库存的候选，{spec.relaxation_hint}。")

    if "ticket" in active and req.scenario == "sold_am" and req.allow_pm:
        reasons.append("模拟上午场售罄，已查询允许的下午场。")
    if conflicts:
        reasons.append(f"{conflicts} 个组合的步行时间超出衔接窗口，已排除。")
    if over_walk:
        reasons.append(
            f"{len(over_walk)} 个组合超过最大接驳时间限制（≤{req.max_walk} 分钟，最短需 {min(over_walk)} 分钟）。"
        )
    if over_budget:
        reasons.append(f"{len(over_budget)} 个组合超过预算；其中费用上限最低为 ¥{min(over_budget)}。")
    if not feasible and budget_uncertain:
        reasons.append(
            f"存在 {len(budget_uncertain)} 个餐费估算区间跨过预算上限的待确认组合，建议小幅上调预算后锁定。"
        )

    plans: list[dict[str, Any]] = []
    if feasible:
        primary_obj = ontology.get_objective(req.priority)
        contrast_id = "price" if primary_obj.id != "price" else "walk"
        contrast_obj = ontology.get_objective(contrast_id)

        primary_ranked = sorted(feasible, key=lambda p: ontology.rank_key(primary_obj.id, p))
        contrast_ranked = sorted(feasible, key=lambda p: ontology.rank_key(contrast_obj.id, p))

        for ranked, obj_label in (
            (primary_ranked, primary_obj.label),
            (contrast_ranked, contrast_obj.label),
        ):
            pick = ranked[0]
            if plans and pick["id"] == plans[0]["id"]:
                pick = next(
                    (
                        p
                        for p in ranked
                        if p["id"] != plans[0]["id"]
                        and (p["walk"], p["high"], p["entry"])
                        != (plans[0]["walk"], plans[0]["high"], plans[0]["entry"])
                    ),
                    None,
                )
                obj_label = "另一种安排"
            if pick:
                plans.append(dict(pick, title=obj_label))

    return {
        "plans": plans,
        "reasons": reasons,
        "conflicts": conflicts,
        "over_count": len(over_budget),
        "active_domains": active,
    }
