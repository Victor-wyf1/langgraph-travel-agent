"""Ontology-driven read-only tool synthesizer with strict role-based least-privilege isolation.

Every registered DomainSpec automatically receives its own whitelisted read-only inventory tool
plus spatial transfer and cancellation policy tools; write actions never exist as LLM tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from .ontology import DEFAULT_ONTOLOGY, DomainSpec, OntologyRegistry, TransferMode
from .suppliers import lookup_walk_minutes, query_domain_inventory


class ToolBudgetExceededError(RuntimeError):
    """Raised when a domain agent exceeds its per-run tool invocation budget."""


def domain_tool_name(kind: str) -> str:
    return f"query_{kind}_options"


@dataclass
class DomainToolContext:
    """Isolated per-branch context capturing authoritative ontology candidates and call trace."""

    role: str  # "consult" or any registered DomainSpec.kind
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY
    request: dict[str, Any] = field(default_factory=dict)
    used: dict[str, int] = field(default_factory=dict)
    max_calls: int = 4
    calls: list[dict[str, Any]] = field(default_factory=list)
    discovered: dict[str, dict[str, Any]] = field(default_factory=dict)

    def allowed_tools(self) -> frozenset[str]:
        if self.role == "consult":
            return frozenset({"get_cancellation_terms", "get_transfer_minutes"})
        if not self.ontology.has_domain(self.role):
            raise PermissionError(f"未在本体注册表中找到角色: {self.role}")
        return frozenset(
            {
                domain_tool_name(self.role),
                "get_transfer_minutes",
                "get_cancellation_terms",
            }
        )

    def guard(self, tool_name: str) -> None:
        if tool_name not in self.allowed_tools():
            raise PermissionError(f"角色 {self.role} 无权调用未授权工具 {tool_name}")
        if len(self.calls) >= self.max_calls:
            raise ToolBudgetExceededError(
                f"角色 {self.role} 工具调用次数已达上限 ({self.max_calls})"
            )

    def record(
        self,
        tool_name: str,
        args: dict[str, Any],
        candidates: list[dict[str, Any]] | None = None,
    ) -> None:
        self.calls.append(
            {
                "tool": tool_name,
                "args": args,
                "returned": len(candidates) if candidates is not None else None,
            }
        )
        if candidates:
            for item in candidates:
                self.discovered[item["resource"]] = item

    def available_candidates(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        spec: DomainSpec | None = (
            self.ontology.get_domain(self.role)
            if self.ontology.has_domain(self.role)
            else None
        )
        res_slots = (
            {r.resource: r.slot for r in spec.resources}
            if spec is not None
            else {}
        )
        for item in self.discovered.values():
            if not item.get("available"):
                continue
            if res_slots.get(item["resource"]) == "pm" and not self.request.get("allow_pm", True):
                continue
            clean = {
                k: v
                for k, v in item.items()
                if k
                not in (
                    "available",
                    "remaining",
                    "capacity",
                    "adult_accompanied",
                    "temporal_role",
                )
            }
            out.append(clean)
        return out


class TermsArgs(BaseModel):
    domain: str = Field(
        default="all",
        description="要查询退改条款的业务本体标识（如 ticket、meal、hotel 或 all 表示全部）",
    )


class TransferArgs(BaseModel):
    origin: str = Field(description="起点空间节点名称，如 湖滨码头、湖滨茶楼、巷里小馆")
    destination: str = Field(description="终点空间节点名称，如 湖滨茶楼、巷里小馆、湖畔山居、南巷客栈")
    mode: TransferMode = Field(default="walk", description="空间接驳方式：walk（步行）、drive（驾车）或 water（水路）")


class SlotQueryArgs(BaseModel):
    slot: Literal["am", "pm"] = Field(
        description="场次标识：am（上午场）或 pm（下午备选场）"
    )


class WindowQueryArgs(BaseModel):
    min_start: int | None = Field(
        default=None,
        description="可选：最早开始时间（自 00:00 起的分钟数，例如 660 表示 11:00）",
    )
    max_start: int | None = Field(
        default=None,
        description="可选：最晚开始时间（自 00:00 起的分钟数，例如 750 表示 12:30）",
    )


class UnitQueryArgs(BaseModel):
    prefer_single_unit: bool = Field(
        default=False,
        description="是否仅查看单间/单台即可容纳全团的资源；默认 False 返回全部合规组合供主图比选",
    )


class DefaultDomainQueryArgs(BaseModel):
    pass


def _build_domain_search_tool(ctx: DomainToolContext, spec: DomainSpec) -> BaseTool:
    req = ctx.request
    t_name = domain_tool_name(spec.kind)
    dims = set(spec.filter_dimensions)

    if "slot" in dims:

        def _query_by_slot(slot: Literal["am", "pm"]) -> dict[str, Any]:
            ctx.guard(t_name)
            if slot == "pm" and not req.get("allow_pm", True):
                ctx.record(t_name, {"slot": slot}, [])
                return {
                    "domain": spec.kind,
                    "slot": slot,
                    "allowed": False,
                    "reason": "用户当前不允许下午场（allow_pm=False）",
                    "candidates": [],
                }
            rows = query_domain_inventory(
                spec.kind,
                adults=int(req["adults"]),
                ages=[int(a) for a in req.get("ages", [])],
                used=ctx.used,
                scenario=str(req.get("scenario", "normal")),
                slots=[slot],
                ontology=ctx.ontology,
            )
            ctx.record(t_name, {"slot": slot}, rows)
            return {"domain": spec.kind, "slot": slot, "allowed": True, "candidates": rows}

        return StructuredTool.from_function(
            func=_query_by_slot,
            name=t_name,
            description=f"只读查询【{spec.label}】指定场次（am/pm）的资格报价、空间落点与实时余量。",
            args_schema=SlotQueryArgs,
        )

    if "time_window" in dims:

        def _query_by_window(
            min_start: int | None = None,
            max_start: int | None = None,
        ) -> dict[str, Any]:
            ctx.guard(t_name)
            rows = query_domain_inventory(
                spec.kind,
                adults=int(req["adults"]),
                ages=[int(a) for a in req.get("ages", [])],
                used=ctx.used,
                scenario=str(req.get("scenario", "normal")),
                min_start=min_start,
                max_start=max_start,
                ontology=ctx.ontology,
            )
            ctx.record(t_name, {"min_start": min_start, "max_start": max_start}, rows)
            return {"domain": spec.kind, "candidates": rows}

        return StructuredTool.from_function(
            func=_query_by_window,
            name=t_name,
            description=f"只读查询【{spec.label}】容量、时间窗口、费用口径与实时余量。",
            args_schema=WindowQueryArgs,
        )

    if "single_unit" in dims:

        def _query_by_unit(prefer_single_unit: bool = False) -> dict[str, Any]:
            ctx.guard(t_name)
            rows = query_domain_inventory(
                spec.kind,
                adults=int(req["adults"]),
                ages=[int(a) for a in req.get("ages", [])],
                used=ctx.used,
                scenario=str(req.get("scenario", "normal")),
                prefer_single_unit=prefer_single_unit,
                ontology=ctx.ontology,
            )
            ctx.record(t_name, {"prefer_single_unit": prefer_single_unit}, rows)
            return {"domain": spec.kind, "candidates": rows}

        return StructuredTool.from_function(
            func=_query_by_unit,
            name=t_name,
            description=f"只读查询【{spec.label}】资源规格、成人监护资格、所需数量与实时库存。",
            args_schema=UnitQueryArgs,
        )

    def _query_default() -> dict[str, Any]:
        ctx.guard(t_name)
        rows = query_domain_inventory(
            spec.kind,
            adults=int(req["adults"]),
            ages=[int(a) for a in req.get("ages", [])],
            used=ctx.used,
            scenario=str(req.get("scenario", "normal")),
            ontology=ctx.ontology,
        )
        ctx.record(t_name, {}, rows)
        return {"domain": spec.kind, "candidates": rows}

    return StructuredTool.from_function(
        func=_query_default,
        name=t_name,
        description=f"只读查询【{spec.label}】全部候选资源、报价与实时库存。",
        args_schema=DefaultDomainQueryArgs,
    )


def build_readonly_tools(ctx: DomainToolContext) -> list[BaseTool]:
    """Synthesize role-isolated read-only tools directly from OntologyRegistry."""
    ont = ctx.ontology
    labels = ont.labels_map()
    terms = ont.terms_map()

    def _get_terms(domain: str = "all") -> dict[str, Any]:
        ctx.guard("get_cancellation_terms")
        if domain == "all" or not ont.has_domain(domain):
            keys = list(ont.domain_ids())
        else:
            keys = [domain]
        payload = {k: {"label": labels[k], "terms": terms[k]} for k in keys}
        ctx.record("get_cancellation_terms", {"domain": domain})
        return payload

    def _get_transfer(
        origin: str,
        destination: str,
        mode: TransferMode = "walk",
    ) -> dict[str, Any]:
        ctx.guard("get_transfer_minutes")
        minutes = lookup_walk_minutes(origin, destination, mode=mode, ontology=ont)
        ctx.record(
            "get_transfer_minutes",
            {"origin": origin, "destination": destination, "mode": mode},
        )
        return {
            "origin": origin,
            "destination": destination,
            "mode": mode,
            "transfer_minutes": minutes,
            "reachable": minutes is not None,
        }

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            func=_get_terms,
            name="get_cancellation_terms",
            description="只读查询指定业务本体（或 all 全部）的官方退订与取消条款。",
            args_schema=TermsArgs,
        ),
        StructuredTool.from_function(
            func=_get_transfer,
            name="get_transfer_minutes",
            description="只读查询两个空间地点节点之间的接驳分钟数（支持 walk/drive/water）。",
            args_schema=TransferArgs,
        ),
    ]

    if ctx.role != "consult":
        spec = ont.get_domain(ctx.role)
        tools.insert(0, _build_domain_search_tool(ctx, spec))

    allowed = ctx.allowed_tools()
    for t in tools:
        assert t.name in allowed
    return tools
