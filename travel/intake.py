"""Ontology-aware intake routing and structured requirement extraction."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from .agents import analyze_intake, decision_to_fields, run_consult_agent
from .llm import build_chat_model
from .ontology import DEFAULT_ONTOLOGY, OntologyRegistry


def extract(
    text: str,
    *,
    llm: BaseChatModel | None = None,
    current_request: dict[str, Any] | None = None,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Extract structured trip constraint fields and active ontology domains via ChatModel."""
    model = build_chat_model(llm)
    decision, _ = analyze_intake(model, text, current_request, ontology=ontology)
    return decision_to_fields(decision, ontology=ontology)


def route_text(
    text: str,
    *,
    llm: BaseChatModel | None = None,
    current_request: dict[str, Any] | None = None,
    ontology: OntologyRegistry = DEFAULT_ONTOLOGY,
) -> dict[str, Any]:
    """Route natural language input through DeepSeek intent router and ontology read-only tools."""
    model = build_chat_model(llm)
    decision, _ = analyze_intake(model, text, current_request, ontology=ontology)
    if decision.intent == "consult":
        res = run_consult_agent(
            model,
            text,
            domains=decision.consult_domains or None,
            ontology=ontology,
        )
        return {"intent": "consult", "message": res["message"]}
    if decision.intent == "requirements":
        fields = decision_to_fields(decision, ontology=ontology)
        if fields:
            out: dict[str, Any] = {"intent": "requirements", "fields": fields}
            if fields.get("kids", 0) > 0 and len(fields.get("ages", [])) != fields["kids"]:
                out["missing"] = ["ages"]
                out["message"] = (
                    f"已识别 {fields['kids']} 位儿童，请补充每位儿童的周岁年龄（0–17 岁）以便计算票价与容量资格。"
                )
            return out
    if decision.intent in ("check_progress", "book"):
        return {
            "intent": decision.intent,
            "message": decision.message
            or (
                "请在当前行程卡片查看已订分项与进度。"
                if decision.intent == "check_progress"
                else "为保障资金与条款安全，请在方案卡片勾选具体分项并点击确认提交预约。"
            ),
        }
    labels_str = "、".join(ontology.labels_map().values())
    return {
        "intent": "clarify",
        "message": decision.message
        or f"目前可查询{labels_str}的退订条款。要填写条件，请直接描述出行人数、日期或预算。",
    }
