"""DeepSeek cloud API ChatModel factory and token usage accounting (no local weights)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_PATH, override=False)


class LLMNotConfiguredError(RuntimeError):
    """Raised when no ChatModel is injected and DEEPSEEK_API_KEY is not configured."""


def build_chat_model(llm: BaseChatModel | None = None) -> BaseChatModel:
    """Return an injected BaseChatModel or construct a cloud ChatDeepSeek API client."""
    if llm is not None:
        return llm
    load_dotenv(ENV_PATH, override=False)
    api_key = (os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise LLMNotConfiguredError(
            "未配置 DEEPSEEK_API_KEY，请在项目根目录 .env 中填入 DeepSeek API Key。"
        )
    model_name = (os.getenv("TRAVEL_LLM_MODEL") or "deepseek-chat").strip()
    api_base = (os.getenv("DEEPSEEK_API_BASE") or os.getenv("OPENAI_BASE_URL") or "").strip()
    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": 0,
        "max_retries": 2,
        "timeout": 30,
    }
    if api_base:
        kwargs["api_base"] = api_base
    return ChatDeepSeek(**kwargs)


def extract_token_usage(message: Any) -> dict[str, int]:
    """Extract prompt/completion/total token counts from a LangChain AIMessage."""
    if isinstance(message, AIMessage):
        meta = getattr(message, "usage_metadata", None)
        if isinstance(meta, dict):
            inp = int(meta.get("input_tokens", 0) or 0)
            out = int(meta.get("output_tokens", 0) or 0)
            tot = int(meta.get("total_tokens", inp + out) or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
        resp = getattr(message, "response_metadata", None) or {}
        usage = resp.get("token_usage") or resp.get("usage") or {}
        if isinstance(usage, dict) and usage:
            inp = int(usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0) or 0)
            out = int(usage.get("completion_tokens", 0) or usage.get("output_tokens", 0) or 0)
            tot = int(usage.get("total_tokens", inp + out) or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
