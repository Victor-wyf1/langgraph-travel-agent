"""Ontology-driven LangGraph StateGraph.

Uses a single generic `domain_agent` node dynamically fanned out via `Send("domain_agent", ...)`
across whichever ontology domains are active for the trip, eliminating hardcoded domain nodes.
"""

from __future__ import annotations

from time import time_ns
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .agents import analyze_intake, decision_to_fields, run_consult_agent, run_domain_agent
from .llm import build_chat_model
from .ontology import DEFAULT_ONTOLOGY, OntologyRegistry
from .planner import Request, combine_candidates, reusable_candidates
from .tools import domain_tool_name

MAX_SEARCH_ROUNDS = 2
MAX_DOMAIN_TOOL_CALLS = 4


def _resettable_list(
    existing: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if update is None:
        return list(existing or [])
    if isinstance(update, dict) and update.get("__reset__"):
        return list(update.get("items", []))
    return list(existing or []) + list(update)


class TripGraphState(TypedDict, total=False):
    trip_id: str
    plan_version: int
    input_mode: Literal["structured", "text"]
    user_text: str
    draft_request: dict[str, Any]
    request: dict[str, Any]
    active_domains: list[str]
    intent: str
    reply_message: str
    missing_fields: list[str]
    clarification_question: str
    used: dict[str, int]
    reuse: dict[str, list[dict[str, Any]]]
    search_round: int
    max_rounds: int
    to_search: list[str]
    replan_domains: list[str]
    search_hints: dict[str, str]
    branch_results: Annotated[list[dict[str, Any]], _resettable_list]
    candidates: dict[str, list[dict[str, Any]]]
    trace: list[dict[str, Any]]
    plans: list[dict[str, Any]]
    reasons: list[str]
    token_usage: dict[str, int]
    stage: str
    last_decision: dict[str, Any]


def _check_draft_completeness(
    draft: dict[str, Any],
    ontology: OntologyRegistry,
) -> tuple[list[str], str]:
    missing: list[str] = []
    if not draft.get("day"):
        missing.append("day")
    if draft.get("adults") is None:
        missing.append("adults")
    kids = draft.get("kids")
    ages = draft.get("ages")
    # Ask for child ages whenever any active ontology domain depends on 'ages' or 'party_count'.
    active = ontology.normalize_active_domains(draft.get("domains"))
    needs_ages = any("ages" in ontology.get_domain(k).invalidation_keys for k in active)
    if kids and needs_ages and (not isinstance(ages, list) or len(ages) != int(kids)):
        missing.append("ages")
    elif kids and not needs_ages and not isinstance(ages, list):
        # Populate neutral placeholder ages if only party_count matters for the chosen subset,
        # unless age-tiered domain is active.
        pass
    if draft.get("budget") is None:
        missing.append("budget")

    if not missing:
        return [], ""

    labels = {
        "day": "出发日期",
        "adults": "成人人数",
        "ages": f"{kids} 位儿童各自的周岁年龄（0–17 岁）" if kids else "儿童周岁年龄",
        "budget": "全团总预算（元）",
    }
    needed = "、".join(labels[m] for m in missing)
    return missing, f"还需补充以下必要信息才能准确核算票价与排期：{needed}。"


def build_trip_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
):
    """Compile the ontology-driven stateful LangGraph workflow."""

    def get_model() -> BaseChatModel:
        return build_chat_model(llm)

    def intake_node(state: TripGraphState) -> dict[str, Any]:
        version = int(state.get("plan_version") or 1)
        max_rounds = int(state.get("max_rounds") or MAX_SEARCH_ROUNDS)

        if state.get("input_mode") == "structured" and state.get("request"):
            req = Request.model_validate(state["request"])
            active = req.active_domains(ontology)
            data = req.model_dump(mode="json")
            if data.get("domains") is not None:
                data["domains"] = active
            return {
                "plan_version": version,
                "max_rounds": max_rounds,
                "intent": "requirements",
                "active_domains": active,
                "draft_request": {**data, "kids": len(data.get("ages", []))},
                "request": data,
                "missing_fields": [],
                "clarification_question": "",
                "reply_message": "",
                "search_round": 0,
                "replan_domains": [],
                "search_hints": {},
                "stage": "planning",
            }

        model = get_model()
        text = (state.get("user_text") or "").strip()
        draft = dict(state.get("draft_request") or {})
        decision, intake_tokens = analyze_intake(
            model, text, draft or None, ontology=ontology
        )
        prior_tokens = dict(
            state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        for k in prior_tokens:
            prior_tokens[k] += intake_tokens.get(k, 0)

        if decision.intent == "consult":
            res = run_consult_agent(
                model,
                text,
                domains=decision.consult_domains or None,
                ontology=ontology,
            )
            for k in prior_tokens:
                prior_tokens[k] += res["tokens"].get(k, 0)
            return {
                "plan_version": version,
                "intent": "consult",
                "reply_message": res["message"],
                "token_usage": prior_tokens,
                "stage": "consulted",
            }

        if decision.intent == "check_progress":
            return {
                "plan_version": version,
                "intent": "check_progress",
                "reply_message": decision.message or f"当前行程版本为 v{version}。",
                "token_usage": prior_tokens,
                "stage": "checked",
            }

        if decision.intent == "book" and state.get("plans"):
            return {
                "plan_version": version,
                "intent": "book",
                "reply_message": "已进入下单确认关口，请明确核对并确认拟预约的具体分项。",
                "token_usage": prior_tokens,
                "stage": "awaiting_confirmation",
            }

        if decision.intent == "clarify":
            labels_str = "、".join(ontology.labels_map().values())
            msg = (
                decision.message
                or f"目前支持{labels_str}行程规划与退订条款咨询。请描述出行人数、日期与预算。"
            )
            return {
                "plan_version": version,
                "intent": "clarify",
                "missing_fields": ["intent"],
                "clarification_question": msg,
                "reply_message": msg,
                "token_usage": prior_tokens,
                "stage": "awaiting_clarification",
            }

        patch = decision_to_fields(decision, ontology=ontology)
        if "kids" in patch and patch["kids"] == 0:
            patch["ages"] = []
        draft.update(patch)
        missing, question = _check_draft_completeness(draft, ontology)
        if missing:
            msg = decision.message or question
            return {
                "plan_version": version,
                "intent": "requirements",
                "draft_request": draft,
                "missing_fields": missing,
                "clarification_question": question,
                "reply_message": msg,
                "token_usage": prior_tokens,
                "stage": "awaiting_clarification",
            }

        kids_n = int(draft.get("kids") or 0)
        resolved_ages = draft.get("ages")
        if resolved_ages is None:
            resolved_ages = [8] * kids_n if kids_n > 0 else []

        candidate_req: dict[str, Any] = {
            "day": draft["day"],
            "adults": draft["adults"],
            "ages": resolved_ages,
            "budget": draft["budget"],
            "allow_pm": draft.get("allow_pm", True),
            "priority": draft.get("priority", "walk"),
            "max_walk": draft.get("max_walk"),
            "domains": draft.get("domains"),
            "scenario": draft.get("scenario", "normal"),
        }
        try:
            req = Request.model_validate(candidate_req)
            active = req.active_domains(ontology)
        except ValueError as err:
            return {
                "plan_version": version,
                "intent": "requirements",
                "draft_request": draft,
                "missing_fields": ["validation"],
                "clarification_question": str(err),
                "reply_message": str(err),
                "token_usage": prior_tokens,
                "stage": "awaiting_clarification",
            }

        valid_data = req.model_dump(mode="json")
        if valid_data.get("domains") is not None:
            valid_data["domains"] = active

        # Compute ontology-driven candidate reuse for conversational multi-turn edits!
        computed_reuse = dict(state.get("reuse") or {})
        if not computed_reuse and state.get("request") and state.get("candidates"):
            prev_snapshot = {
                "request": state["request"],
                "candidates": state["candidates"],
                "used": state.get("used") or {},
            }
            computed_reuse = reusable_candidates(
                prev_snapshot,
                valid_data,
                state.get("used") or {},
                ontology=ontology,
            )

        return {
            "plan_version": version,
            "max_rounds": max_rounds,
            "intent": "requirements",
            "active_domains": active,
            "draft_request": {**valid_data, "kids": len(valid_data["ages"])},
            "request": valid_data,
            "reuse": computed_reuse,
            "missing_fields": [],
            "clarification_question": "",
            "reply_message": "",
            "search_round": 0,
            "replan_domains": [],
            "search_hints": {},
            "token_usage": prior_tokens,
            "stage": "planning",
        }

    def route_after_intake(
        state: TripGraphState,
    ) -> Literal["clarify_gate", "prepare_dispatch", "decision_gate", "__end__"]:
        intent = state.get("intent")
        if intent in ("consult", "check_progress"):
            return "__end__"
        if intent == "book" and state.get("plans"):
            return "decision_gate"
        if state.get("missing_fields"):
            return "clarify_gate"
        return "prepare_dispatch"

    def clarify_gate(state: TripGraphState) -> dict[str, Any]:
        resumed = interrupt(
            {
                "type": "clarification",
                "plan_version": state.get("plan_version", 1),
                "missing_fields": state.get("missing_fields", []),
                "question": state.get("clarification_question", ""),
                "draft_request": state.get("draft_request", {}),
            }
        )
        if isinstance(resumed, dict) and "request" in resumed:
            return {
                "input_mode": "structured",
                "request": resumed["request"],
                "used": resumed.get("used", state.get("used", {})),
                "reuse": resumed.get("reuse", {}),
                "plan_version": resumed.get("plan_version", state.get("plan_version", 1)),
            }
        text = resumed["text"] if isinstance(resumed, dict) and "text" in resumed else str(resumed)
        updates: dict[str, Any] = {"input_mode": "text", "user_text": text}
        if isinstance(resumed, dict):
            for key in ("used", "reuse", "plan_version"):
                if key in resumed:
                    updates[key] = resumed[key]
        return updates

    def prepare_dispatch(state: TripGraphState) -> dict[str, Any]:
        round_no = int(state.get("search_round") or 0) + 1
        version = int(state.get("plan_version") or 1)
        active = state.get("active_domains") or ontology.normalize_active_domains(
            (state.get("request") or {}).get("domains")
        )
        labels = ontology.labels_map()

        if round_no == 1:
            reuse_source = state.get("reuse") or {}
            to_search = [k for k in active if k not in reuse_source]
        else:
            replan = set(state.get("replan_domains") or [])
            prev_cands = state.get("candidates") or {}
            reuse_source = {k: prev_cands.get(k, []) for k in active if k not in replan}
            to_search = [k for k in active if k in replan]

        reused_items: list[dict[str, Any]] = []
        for kind in active:
            if kind in reuse_source:
                ts = time_ns()
                cands = reuse_source[kind]
                reused_items.append(
                    {
                        "kind": kind,
                        "plan_version": version,
                        "round": round_no,
                        "candidates": cands,
                        "trace": {
                            "node": labels[kind],
                            "kind": kind,
                            "round": round_no,
                            "count": len(cands),
                            "reused": True,
                            "tool_calls": [],
                            "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                            "note": "复用上一版有效候选",
                            "started": ts,
                            "finished": ts,
                        },
                    }
                )

        return {
            "active_domains": active,
            "search_round": round_no,
            "to_search": to_search,
            "branch_results": {"__reset__": True, "items": reused_items},
            "stage": "searching",
        }

    def route_dispatch(state: TripGraphState):
        to_search = state.get("to_search") or []
        if not to_search:
            return "merge_and_schedule"
        hints = state.get("search_hints") or {}
        return [
            Send(
                "domain_agent",
                {
                    "kind": kind,
                    "plan_version": state["plan_version"],
                    "round": state["search_round"],
                    "request": state["request"],
                    "used": state.get("used") or {},
                    "hint": hints.get(kind),
                },
            )
            for kind in to_search
        ]

    def domain_agent_node(payload: dict[str, Any]) -> dict[str, Any]:
        model = get_model()
        kind = payload["kind"]
        res = run_domain_agent(
            model,
            kind,
            payload["request"],
            payload.get("used") or {},
            round_no=int(payload.get("round") or 1),
            hint=payload.get("hint"),
            max_tool_calls=MAX_DOMAIN_TOOL_CALLS,
            ontology=ontology,
        )
        res["plan_version"] = payload["plan_version"]
        res["round"] = payload["round"]
        return {"branch_results": [res]}

    def merge_and_schedule(state: TripGraphState) -> dict[str, Any]:
        version = state["plan_version"]
        round_no = state["search_round"]
        req = Request.model_validate(state["request"])
        active = req.active_domains(ontology)

        valid = [
            item
            for item in (state.get("branch_results") or [])
            if item.get("plan_version") == version and item.get("round") == round_no
        ]
        by_kind = {item["kind"]: item for item in valid}
        candidates = {k: by_kind.get(k, {}).get("candidates", []) for k in active}
        traces = [by_kind[k]["trace"] for k in active if k in by_kind]

        tokens = dict(
            state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        for tr in traces:
            t_usage = tr.get("tokens") or {}
            for k in tokens:
                tokens[k] += int(t_usage.get(k, 0))

        combined = combine_candidates(req, candidates, ontology=ontology)
        plans = combined["plans"]
        reasons = list(combined["reasons"])

        # Generic ontology-driven local replanning across active domains.
        replan_domains: list[str] = []
        search_hints: dict[str, str] = {}
        max_rounds = int(state.get("max_rounds") or MAX_SEARCH_ROUNDS)

        if not plans and round_no < max_rounds:
            for kind in active:
                spec = ontology.get_domain(kind)
                t_name = domain_tool_name(kind)
                calls = by_kind.get(kind, {}).get("trace", {}).get("tool_calls", [])
                if "slot" in spec.filter_dimensions and not candidates[kind] and req.allow_pm:
                    queried_slots = {
                        c.get("args", {}).get("slot") for c in calls if c.get("tool") == t_name
                    }
                    if "pm" not in queried_slots:
                        replan_domains.append(kind)
                        search_hints[kind] = "上午场无可用余量，用户允许下午场，请查询 slot='pm' 备选场次。"

                if "time_window" in spec.filter_dimensions and (
                    combined["conflicts"] > 0 or not candidates[kind]
                ):
                    narrowed = any(
                        c.get("tool") == t_name
                        and (
                            c.get("args", {}).get("min_start") is not None
                            or c.get("args", {}).get("max_start") is not None
                        )
                        for c in calls
                    )
                    if narrowed:
                        replan_domains.append(kind)
                        search_hints[kind] = (
                            "上一轮时间窗口过滤过窄导致跨域接驳冲突，请不传 min_start/max_start 查询全部可用时段。"
                        )

        if replan_domains:
            return {
                "active_domains": active,
                "candidates": candidates,
                "trace": traces,
                "plans": [],
                "reasons": reasons,
                "replan_domains": replan_domains,
                "search_hints": search_hints,
                "token_usage": tokens,
                "stage": "replanning",
            }

        return {
            "active_domains": active,
            "candidates": candidates,
            "trace": traces,
            "plans": plans,
            "reasons": reasons,
            "replan_domains": [],
            "search_hints": {},
            "token_usage": tokens,
            "stage": "awaiting_confirmation" if plans else "awaiting_relaxation",
        }

    def route_after_merge(
        state: TripGraphState,
    ) -> Literal["prepare_dispatch", "decision_gate"]:
        if state.get("replan_domains"):
            return "prepare_dispatch"
        return "decision_gate"

    def decision_gate(state: TripGraphState) -> dict[str, Any]:
        has_plans = bool(state.get("plans"))
        action = interrupt(
            {
                "type": "confirmation" if has_plans else "relax_constraints",
                "prompt": (
                    "是否按以下明细提交订单？"
                    if has_plans
                    else "当前约束下暂无可行组合，请放宽条件后重试或放弃本次行程。"
                ),
                "plan_version": state.get("plan_version", 1),
                "active_domains": state.get("active_domains", []),
                "plans": state.get("plans", []),
                "reasons": state.get("reasons", []),
            }
        )
        if not isinstance(action, dict):
            action = {"type": "unknown"}

        act_type = action.get("type")
        if act_type == "edit":
            next_version = int(action.get("plan_version") or (state.get("plan_version", 1) + 1))
            updates: dict[str, Any] = {
                "plan_version": next_version,
                "used": action.get("used", {}),
                "reuse": action.get("reuse", {}),
                "last_decision": {"type": "edit", "plan_version": next_version},
            }
            if "request" in action:
                updates["input_mode"] = "structured"
                updates["request"] = action["request"]
            else:
                updates["input_mode"] = "text"
                updates["user_text"] = action.get("text", "")
            return updates

        if act_type == "decline":
            return {
                "stage": "declined",
                "last_decision": {"type": "decline", "plan_version": state.get("plan_version", 1)},
            }

        if act_type == "book":
            complete = bool(action.get("complete"))
            return {
                "stage": "completed" if complete else "awaiting_confirmation",
                "last_decision": {
                    "type": "book",
                    "plan_id": action.get("plan_id"),
                    "items": action.get("items", []),
                    "complete": complete,
                },
            }

        return {"last_decision": action}

    def route_after_decision(
        state: TripGraphState,
    ) -> Literal["intake", "decision_gate", "__end__"]:
        decision = state.get("last_decision") or {}
        dtype = decision.get("type")
        if dtype == "edit":
            return "intake"
        if dtype == "decline":
            return "__end__"
        if dtype == "book":
            return "__end__" if decision.get("complete") else "decision_gate"
        return "decision_gate"

    builder = StateGraph(TripGraphState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify_gate", clarify_gate)
    builder.add_node("prepare_dispatch", prepare_dispatch)
    builder.add_node("domain_agent", domain_agent_node)
    builder.add_node("merge_and_schedule", merge_and_schedule)
    builder.add_node("decision_gate", decision_gate)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        ["clarify_gate", "prepare_dispatch", "decision_gate", END],
    )
    builder.add_edge("clarify_gate", "intake")
    builder.add_conditional_edges(
        "prepare_dispatch",
        route_dispatch,
        ["domain_agent", "merge_and_schedule"],
    )
    builder.add_edge("domain_agent", "merge_and_schedule")
    builder.add_conditional_edges(
        "merge_and_schedule",
        route_after_merge,
        ["prepare_dispatch", "decision_gate"],
    )
    builder.add_conditional_edges(
        "decision_gate",
        route_after_decision,
        ["intake", "decision_gate", END],
    )

    return builder.compile(checkpointer=checkpointer)
