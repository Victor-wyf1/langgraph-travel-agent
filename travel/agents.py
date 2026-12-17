"""Ontology-driven DeepSeek intent routing, on-demand domain activation, and generic domain Agents."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from time import time_ns
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field, model_validator

from .llm import extract_token_usage
from .ontology import DEFAULT_ONTOLOGY, ZONE, OntologyRegistry
from .tools import (
    DomainToolContext,
    ToolBudgetExceededError,
    build_readonly_tools,
    domain_tool_name,
)


class IntakeDecision(BaseModel):
    """Structured output produced by the DeepSeek intake router."""

    intent: Literal["requirements", "consult", "check_progress", "book", "clarify"] = Field(
        description=(
            "用户意图分类："
            "requirements=提供或修改出行条件（人数/年龄/日期/预算/时段/偏好/按需勾选的业务类别）；"
            "consult=询问退订取消政策、接驳距离等目录规则；"
            "check_progress=查询当前行程规划或订单进度；"
            "book=明确提出想预订/下单当前方案；"
            "clarify=与当前景区行程/退改无关的问题（如查天气、闲聊）或意图不明需提示支持范围。"
        )
    )
    consult_domains: list[str] = Field(
        default_factory=list,
        description="当 intent=consult 时，用户问及的业务本体标识列表；未指明具体分项则留空表示全部。",
    )
    domains: list[str] | None = Field(
        default=None,
        description=(
            "仅当用户明确指定只预订部分业务类别或排除某类业务时填写（例如“只订游船和午餐，不住酒店”填 ['ticket', 'meal']）；"
            "用户未做类别删减时必须保持为 null，以启用默认全套组合。"
        ),
    )
    day: str | None = Field(
        default=None,
        description="用户明确提及的出发日期，格式必须为 YYYY-MM-DD；未提及时必须为 null。",
    )
    adults: int | None = Field(
        default=None,
        description="用户明确提及的成人数（如“两大”则为 2）；未提及时为 null。",
    )
    kids: int | None = Field(
        default=None,
        description="用户明确提及的儿童人数（如“两小”则为 2，“不带小孩”则为 0）；未提及时为 null。",
    )
    ages: list[int] | None = Field(
        default=None,
        description="用户明确给出的每位儿童周岁年龄列表（如“7岁和9岁”则为 [7, 9]）；未给出具体年龄时必须为 null，严禁猜测年龄。",
    )
    budget: int | None = Field(
        default=None,
        description="用户明确提及的全团总预算人民币整数（如“预算1200元”则为 1200）；未提及时为 null。",
    )
    allow_pm: bool | None = Field(
        default=None,
        description="是否接受下午场次：明确表示下午也可以/接受下午为 true，明确只要上午/不接受下午为 false，未提及为 null。",
    )
    priority: Literal["walk", "price", "time"] | None = Field(
        default=None,
        description="跨域评判排序偏好：少走路/少步行为 walk，省预算/便宜优先为 price，省时间/紧凑早出发为 time，未提及为 null。",
    )
    max_walk: int | None = Field(
        default=None,
        description="仅当用户明确设定总步行/接驳硬上限分钟数时填写（如“总步行不超过15分钟”则为 15），否则为 null。",
    )
    message: str | None = Field(
        default=None,
        description="当 intent=clarify 或需要向用户追问缺失信息时的简明中文提示。",
    )

    @model_validator(mode="before")
    @classmethod
    def infer_intent_on_partial_patch(cls, data: Any) -> Any:
        """If LLM emits a partial slot patch dict on a short follow-up turn (e.g. {'day': '...'})
        without repeating `intent`, deterministically infer `intent` instead of failing validation.
        """
        if isinstance(data, dict) and not data.get("intent"):
            req_slots = (
                "day",
                "adults",
                "kids",
                "ages",
                "budget",
                "allow_pm",
                "priority",
                "max_walk",
                "domains",
            )
            if any(data.get(k) is not None for k in req_slots):
                data = {**data, "intent": "requirements"}
            elif data.get("consult_domains"):
                data = {**data, "intent": "consult"}
            else:
                data = {**data, "intent": "clarify"}
        return data


def _upcoming_saturday_iso() -> tuple[str, str]:
    today = datetime.now(ZONE).date()
    sat = today + timedelta(days=(5 - today.weekday()) % 7 or 7)
    weekday_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[today.weekday()]
    return f"{today.isoformat()}（{weekday_cn}）", sat.isoformat()


def analyze_intake(
    llm: BaseChatModel,
    text: str,
    current_request: dict[str, Any] | None = None,
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> tuple[IntakeDecision, dict[str, int]]:
    """Run LLM structured intent classification, constraint extraction, and domain activation."""
    today_str, next_sat = _upcoming_saturday_iso()
    visible_ctx = (
        {
            k: v
            for k, v in current_request.items()
            if k
            in (
                "day",
                "adults",
                "kids",
                "ages",
                "budget",
                "allow_pm",
                "priority",
                "max_walk",
                "domains",
            )
            and v is not None
        }
        if current_request
        else {}
    )
    context_line = (
        f"当前会话已有约束：{json.dumps(visible_ctx, ensure_ascii=False)}"
        if visible_ctx
        else "当前会话尚无已填约束。"
    )
    domain_catalog_desc = "、".join(
        f"{k}（{ontology.get_domain(k).label}，关键词：{'/'.join(ontology.get_domain(k).keywords[:4])}）"
        for k in ontology.domain_ids()
    )
    sys_prompt = (
        "你是景区行程规划与组合预约系统的入口路由 Agent（基于业务本体驱动）。\n"
        f"当前系统已注册的业务本体列表：{domain_catalog_desc}。\n"
        f"当前上海时间日期：{today_str}；下一个周六日期为：{next_sat}。\n"
        f"{context_line}\n"
        "请必须调用 `IntakeDecision` 工具输出结构化决策（不要输出自由文本），严格遵守以下规则：\n"
        "1. 若用户在问退订、取消、退款、订金怎么退或地点接驳时间（即使顺带提到人数如“两大两小，酒店可以退吗？”），"
        "必须优先判为 intent='consult'，只读解答。\n"
        "2. 若用户在问天气、大巴、机票等当前本体未覆盖的问题（如“明天会下雨吗？”），判为 intent='clarify'，"
        "并在 message 中说明当前支持的业务本体与退改咨询范围。\n"
        "3. 若用户在描述或修改出行人数、儿童年龄、出发日、预算、时段、少走路/省预算/省时间偏好或按需选择业务本体，"
        "判为 intent='requirements'，仅提取用户明确给出的字段，未提及字段一律填 null，绝不臆造儿童年龄！若说“周六去”，day 填下一个周六的 YYYY-MM-DD。\n"
        "4. 仅当用户明确要求只订某些品类或排除某品类（如“只订船票和午餐，不住酒店”）时，在 domains 中填入对应本体 ID 列表；否则 domains 必须填 null。\n"
        "5. 若用户明确说“查看进度”判为 check_progress；若说“按这个下单/确认预订”判为 book。"
    )
    msgs = [SystemMessage(content=sys_prompt), HumanMessage(content=text)]
    structured = llm.with_structured_output(IntakeDecision, include_raw=True)
    out = structured.invoke(msgs)
    if isinstance(out, dict) and "parsed" in out:
        decision = out["parsed"]
        usage = extract_token_usage(out.get("raw"))
        if decision is not None:
            return decision, usage
        schema_json = json.dumps(IntakeDecision.model_json_schema(), ensure_ascii=False)
        json_runner = llm.with_structured_output(
            IntakeDecision, method="json_mode", include_raw=True
        )
        out2 = json_runner.invoke(
            [
                SystemMessage(
                    content=sys_prompt
                    + f"\n请严格输出符合以下 JSON Schema 的 JSON 对象：\n{schema_json}"
                ),
                HumanMessage(content=text),
            ]
        )
        if isinstance(out2, dict) and out2.get("parsed") is not None:
            usage2 = extract_token_usage(out2.get("raw"))
            for k in usage:
                usage[k] += usage2.get(k, 0)
            return out2["parsed"], usage
        raise ValueError(f"LLM 结构化意图解析失败: {out.get('parsing_error')}")
    return out, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def decision_to_fields(
    decision: IntakeDecision,
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Convert non-null extracted constraint fields into the API patch format."""
    fields: dict[str, Any] = {}
    if decision.adults is not None:
        fields["adults"] = decision.adults
    if decision.kids is not None:
        fields["kids"] = decision.kids
    if decision.ages is not None:
        fields["ages"] = decision.ages
        fields.setdefault("kids", len(decision.ages))
    if decision.budget is not None:
        fields["budget"] = decision.budget
    if decision.allow_pm is not None:
        fields["allow_pm"] = decision.allow_pm
    if decision.priority is not None:
        fields["priority"] = decision.priority
    if decision.max_walk is not None:
        fields["max_walk"] = decision.max_walk
    if decision.day is not None:
        fields["day"] = decision.day
    if decision.domains:
        valid_domains = [k for k in decision.domains if ontology.has_domain(k)]
        if valid_domains:
            fields["domains"] = ontology.normalize_active_domains(valid_domains)
    return fields


def run_consult_agent(
    llm: BaseChatModel,
    text: str,
    domains: list[str] | None = None,
    *,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Answer read-only policy/transfer consultations grounded in OntologyRegistry."""
    ctx = DomainToolContext(role="consult", ontology=ontology, max_calls=3)
    tools = build_readonly_tools(ctx)
    tool_map = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)

    messages: list[Any] = [
        SystemMessage(
            content=(
                "你是只读咨询助手。遇到退订/取消/退款或空间地点接驳距离问题，必须先调用只读工具 "
                "`get_cancellation_terms` 或 `get_transfer_minutes` 获取准确本体条款与路网数据，再简洁回复用户，"
                "必须原样保留工具返回的官方退改条款文字，严禁编造或承诺下单。"
            )
        ),
        HumanMessage(content=text),
    ]
    total_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    final_text = ""

    for _ in range(3):
        ai: AIMessage = bound.invoke(messages)
        usage = extract_token_usage(ai)
        for k in total_tokens:
            total_tokens[k] += usage[k]
        messages.append(ai)
        if not ai.tool_calls:
            final_text = (ai.content or "").strip() if isinstance(ai.content, str) else ""
            break
        for call in ai.tool_calls:
            name = call["name"]
            args = call.get("args") or {}
            if name not in tool_map:
                obs = {"error": f"工具 {name} 不在只读白名单内"}
            else:
                obs = tool_map[name].invoke(args)
            messages.append(
                ToolMessage(
                    content=json.dumps(obs, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=name,
                )
            )

    labels = ontology.labels_map()
    terms = ontology.terms_map()
    valid_targets = [k for k in (domains or []) if ontology.has_domain(k)]
    target_domains = valid_targets or list(ontology.domain_ids())
    canonical = "；".join(f"{labels[k]}：{terms[k]}" for k in target_domains)
    if not final_text or any(terms[k] not in final_text for k in target_domains if not ctx.calls):
        final_text = f"本地演示目录的退订条款：{canonical}。"
    elif "退" in text or "取消" in text:
        missing_terms = [terms[k] for k in target_domains if terms[k] not in final_text]
        if missing_terms:
            final_text = f"{final_text}（官方条款核对：{canonical}。）"

    return {
        "intent": "consult",
        "message": final_text,
        "tool_calls": ctx.calls,
        "tokens": total_tokens,
    }


def build_domain_system_prompt(kind: str, ontology: OntologyRegistry = DEFAULT_ONTOLOGY) -> str:
    """Synthesize a domain Agent's system prompt directly from its Ontology DomainSpec."""
    spec = ontology.get_domain(kind)
    t_name = domain_tool_name(kind)
    return (
        f"你是【{spec.label}领域 Agent】（本体标识：`{spec.kind}`，时序角色：`{spec.temporal_role}`），"
        f"仅拥有本领域只读查询工具 `{t_name}` 以及空间接驳/条款只读工具，无任何写单权限。\n"
        "职责边界：你只负责全面查回本领域满足人数、资格与库存的真实候选；跨领域的少走路/省预算/省时间全局权衡由主图汇合求解器统一评判，请勿擅自漏查合规候选。\n"
        f"执行策略：\n{spec.agent_instructions}\n"
        "完成工具查询后，用一句话总结可用候选、计价规则与余量情况。"
    )


def run_domain_agent(
    llm: BaseChatModel,
    kind: str,
    request: dict[str, Any],
    used: dict[str, int],
    *,
    round_no: int = 1,
    hint: str | None = None,
    max_tool_calls: int = 4,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Execute any ontology-registered domain Agent's LLM + read-only tool-calling ReAct loop."""
    spec = ontology.get_domain(kind)
    started = time_ns()
    ctx = DomainToolContext(
        role=kind,
        ontology=ontology,
        request=request,
        used=used,
        max_calls=max_tool_calls,
    )
    tools = build_readonly_tools(ctx)
    tool_map = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)

    party_count = int(request["adults"]) + len(request.get("ages", []))
    user_brief = (
        f"行程需求（第 {round_no} 轮搜索 · 业务本体 `{spec.kind}`）：\n"
        f"- 出发日期：{request['day']}\n"
        f"- 成人：{request['adults']} 位，儿童年龄：{request.get('ages', [])}（全团共 {party_count} 人）\n"
        f"- 全团总预算上限：¥{request['budget']}\n"
        f"- 是否允许下午场次（allow_pm）：{request.get('allow_pm', True)}\n"
        f"- 主图全局排序偏好：{request.get('priority', 'walk')}\n"
    )
    if hint:
        user_brief += f"- 主图局部重搜指令：{hint}\n"

    messages: list[Any] = [
        SystemMessage(content=build_domain_system_prompt(kind, ontology)),
        HumanMessage(content=user_brief),
    ]

    total_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    agent_note = ""

    for _ in range(max_tool_calls + 1):
        ai: AIMessage = bound.invoke(messages)
        usage = extract_token_usage(ai)
        for k in total_tokens:
            total_tokens[k] += usage[k]
        messages.append(ai)

        if not ai.tool_calls:
            agent_note = (ai.content or "").strip() if isinstance(ai.content, str) else ""
            break

        for call in ai.tool_calls:
            t_name = call["name"]
            t_args = call.get("args") or {}
            try:
                if t_name not in tool_map:
                    raise PermissionError(f"工具 {t_name} 不在 {kind} 只读白名单内")
                obs = tool_map[t_name].invoke(t_args)
            except (PermissionError, ToolBudgetExceededError, ValueError) as err:
                obs = {"error": str(err)}
            messages.append(
                ToolMessage(
                    content=json.dumps(obs, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=t_name,
                )
            )

    candidates = ctx.available_candidates()
    finished = time_ns()
    return {
        "kind": kind,
        "candidates": candidates,
        "trace": {
            "node": spec.label,
            "kind": kind,
            "round": round_no,
            "count": len(candidates),
            "reused": False,
            "tool_calls": ctx.calls,
            "tokens": total_tokens,
            "note": agent_note,
            "started": started,
            "finished": finished,
        },
    }
