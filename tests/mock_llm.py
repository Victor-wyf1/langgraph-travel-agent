"""LangChain BaseChatModel test double speaking native tool_calls & structured output protocols.

Generically inspects whichever ontology-synthesized `query_<kind>_options` tool is bound, so newly
registered ontology domains work in tests without adding domain-specific branches here.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from time import sleep
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from travel.agents import IntakeDecision
from travel.ontology import ZONE

_DIGITS = dict(zip("零一二三四五六七八九", range(10)))
_DIGITS["两"] = 2
_NUM = r"(?:\d{1,2}|[零一二两三四五六七八九十]{1,3})"


def _cn_num(val: str) -> int | None:
    if val.isdecimal():
        return int(val)
    if "十" in val:
        t, u = val.split("十", 1)
        if t in ("", *_DIGITS) and u in ("", *_DIGITS):
            return _DIGITS.get(t, 1) * 10 + _DIGITS.get(u, 0)
    return _DIGITS.get(val)


class MockTravelChatModel(BaseChatModel):
    """Protocol-faithful BaseChatModel driving ontology-synthesized tool Agents in tests."""

    io_delay_seconds: float = 0.025
    force_narrow_meal_round1: bool = False
    bound_tool_schemas: dict[str, list[str]] = {}

    @property
    def _llm_type(self) -> str:
        return "mock-travel-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any):
        schemas: dict[str, list[str]] = {}
        for t in tools:
            fields = list(t.args_schema.model_fields.keys()) if getattr(t, "args_schema", None) else []
            schemas[t.name] = fields
        return self.model_copy(update={"bound_tool_schemas": schemas})

    def with_structured_output(
        self,
        schema: Any,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ):
        def _invoke(messages: list[BaseMessage]) -> Any:
            human_text = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)), ""
            )
            parsed = self._parse_intake(str(human_text))
            raw = AIMessage(
                content="",
                usage_metadata={"input_tokens": 120, "output_tokens": 35, "total_tokens": 155},
            )
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(_invoke)

    def _parse_intake(self, text: str) -> IntakeDecision:
        if re.search("退订|退票|退款|退费|退钱|退房|可退|能退|可以退|怎么退|取消|退吗", text):
            domains = [
                kind
                for kind, words in (
                    ("ticket", "游船|船票|门票"),
                    ("meal", "餐|桌位|订金"),
                    ("hotel", "住宿|酒店|客房|房间"),
                )
                if re.search(words, text)
            ]
            return IntakeDecision(intent="consult", consult_domains=domains)

        if re.search("进度|订了哪些|查看已订", text):
            return IntakeDecision(intent="check_progress")

        if re.search("下单|确认预订|直接订", text) and not re.search(r"\d", text):
            return IntakeDecision(intent="book")

        if re.search("吗|么|如何|多少|能否|是否|[？?]", text):
            return IntakeDecision(
                intent="clarify",
                message="目前可查询游船、午餐和酒店的退订条款。要填写条件，请直接描述出行人数、日期或预算。",
            )

        adults = kids = budget = allow_pm = priority = day = ages = max_walk = domains = None
        for is_adult, label in (
            (True, r"(?:位成人|个大人|大人|成人|大)"),
            (False, r"(?:位儿童|个孩子|个小孩|儿童|小孩|小)"),
        ):
            m = re.search(rf"({_NUM})\s*{label}", text)
            if m and (n := _cn_num(m[1])) is not None:
                if is_adult:
                    adults = n
                else:
                    kids = n

        found_ages = [_cn_num(s) for s in re.findall(rf"({_NUM})\s*岁", text)]
        if found_ages and None not in found_ages:
            ages = [int(a) for a in found_ages if a is not None]
            if kids is None:
                kids = len(ages)

        if b := re.search(
            r"预算(?:上限|不超过|最多|是|为|加到|调到)?\s*[¥￥]?\s*(\d{1,5})(?:\s*(?:元|块|人民币)|(?=[，,。\s]|$))",
            text,
        ):
            budget = int(b[1])

        if mw := re.search(r"步行(?:总共|最多)?不超过\s*(\d{1,3})\s*分钟", text):
            max_walk = int(mw[1])

        if re.search("不住酒店|不要酒店|不含住宿", text):
            domains = ["ticket", "meal"]

        if re.search("少走路|少步行", text):
            priority = "walk"
        elif re.search("省预算|省钱|便宜优先", text):
            priority = "price"
        elif re.search("省时间|紧凑", text):
            priority = "time"

        if re.search("只(?:要|接受|考虑)?上午|不(?:要|接受|考虑)下午", text):
            allow_pm = False
        elif re.search("下午也(?:可以|行)|可(?:以)?接受下午|也接受下午", text):
            allow_pm = True

        today = datetime.now(ZONE).date()
        if d := re.search(r"\d{4}-\d{2}-\d{2}", text):
            day = d[0]
        elif re.search(r"周六|星期六", text):
            day = (today + timedelta(days=(5 - today.weekday()) % 7 or 7)).isoformat()

        if any(
            v is not None
            for v in (adults, kids, ages, budget, allow_pm, priority, day, max_walk, domains)
        ):
            return IntakeDecision(
                intent="requirements",
                domains=domains,
                day=day,
                adults=adults,
                kids=kids,
                ages=ages,
                budget=budget,
                allow_pm=allow_pm,
                priority=priority,
                max_walk=max_walk,
            )

        return IntakeDecision(
            intent="clarify",
            message="请描述出行条件，或询问某个分项的退订条款。",
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.io_delay_seconds > 0:
            sleep(self.io_delay_seconds)

        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        sys_text = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        human_text = next(
            (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)), ""
        )

        calls: list[dict[str, Any]] = []
        content = ""

        # 1. Consultation tool loop
        if "只读咨询助手" in sys_text:
            if not tool_msgs:
                domain = "all"
                for k, kw in (
                    ("ticket", "游船|船票|门票"),
                    ("meal", "餐|桌位|订金"),
                    ("hotel", "住宿|酒店|客房|房间"),
                ):
                    if re.search(kw, human_text):
                        domain = k
                        break
                calls = [
                    {
                        "id": "call_terms_1",
                        "name": "get_cancellation_terms",
                        "args": {"domain": domain},
                    }
                ]
            else:
                obs = json.loads(str(tool_msgs[-1].content))
                parts = [f"{v['label']}：{v['terms']}" for v in obs.values() if isinstance(v, dict)]
                content = f"本地演示目录的退订条款：{'；'.join(parts)}。"

        # 2. Generic Ontology Domain Agent tool loop (works for ANY query_<kind>_options tool!)
        else:
            search_tool = next(
                (name for name in self.bound_tool_schemas if name.startswith("query_")),
                None,
            )
            if search_tool:
                arg_fields = self.bound_tool_schemas[search_tool]
                if "slot" in arg_fields:
                    allow_pm = (
                        "allow_pm）：True" in human_text or "allow_pm=true" in human_text.lower()
                    )
                    called_slots = set()
                    for tm in tool_msgs:
                        try:
                            data = json.loads(str(tm.content))
                            if "slot" in data:
                                called_slots.add(data["slot"])
                        except json.JSONDecodeError:
                            pass
                    if "am" not in called_slots and "主图局部重搜指令" not in human_text:
                        calls = [
                            {
                                "id": f"call_{search_tool}_am",
                                "name": search_tool,
                                "args": {"slot": "am"},
                            }
                        ]
                    elif allow_pm and "pm" not in called_slots:
                        calls = [
                            {
                                "id": f"call_{search_tool}_pm",
                                "name": search_tool,
                                "args": {"slot": "pm"},
                            }
                        ]
                    else:
                        content = f"已完成 {search_tool} 场次库存与分档计价查询。"
                elif "min_start" in arg_fields:
                    if not tool_msgs:
                        is_round1 = (
                            "第 1 轮搜索" in human_text and "主图局部重搜指令" not in human_text
                        )
                        args = (
                            {"min_start": 800, "max_start": 900}
                            if (self.force_narrow_meal_round1 and is_round1)
                            else {}
                        )
                        calls = [{"id": f"call_{search_tool}_1", "name": search_tool, "args": args}]
                    else:
                        content = f"已完成 {search_tool} 时段与容量查询。"
                elif "prefer_single_unit" in arg_fields:
                    if not tool_msgs:
                        calls = [
                            {
                                "id": f"call_{search_tool}_1",
                                "name": search_tool,
                                "args": {"prefer_single_unit": False},
                            }
                        ]
                    else:
                        content = f"已完成 {search_tool} 资源规格与库存查询。"
                else:
                    if not tool_msgs:
                        calls = [{"id": f"call_{search_tool}_1", "name": search_tool, "args": {}}]
                    else:
                        content = f"已完成 {search_tool} 候选查询。"

        ai = AIMessage(
            content=content,
            tool_calls=calls,
            usage_metadata={"input_tokens": 90, "output_tokens": 25, "total_tokens": 115},
        )
        return ChatResult(generations=[ChatGeneration(message=ai)])
