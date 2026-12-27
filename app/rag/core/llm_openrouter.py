"""OpenRouter chat model adapter (used for both main and utility models)."""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ...config import get_settings

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMNotConfiguredError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


def is_llm_configured() -> bool:
    return bool(get_settings().openrouter_api_key.strip())


def _build_model(
    model_name: str,
    temperature: float,
    max_tokens: int,
    extra_body: dict | None = None,
) -> ChatOpenAI:
    settings = get_settings()
    if not settings.openrouter_api_key.strip():
        raise LLMNotConfiguredError(
            "OPENROUTER_API_KEY is not configured. Add it to .env and restart the app."
        )
    return ChatOpenAI(
        model=model_name,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
        default_headers={
            "HTTP-Referer": settings.openrouter_app_url,
            "X-Title": settings.openrouter_app_title,
        },
        extra_body=extra_body,
    )


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content or "")


def _clean_output(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def chat_complete(
    role: str,
    *,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> str:
    """Run a single system+user chat completion through OpenRouter.

    ``role`` selects the model: ``"main"`` for answer generation,
    ``"utility"`` for rewrites / step-back.
    """
    settings = get_settings()
    if role == "main":
        model_name = settings.openrouter_main_model
        default_max_tokens = settings.llm_answer_max_tokens
    else:
        model_name = settings.openrouter_utility_model
        default_max_tokens = settings.llm_utility_max_tokens

    llm = _build_model(
        model_name,
        temperature=temperature,
        max_tokens=max_tokens or default_max_tokens,
        # Utility model calls (rewrite / step-back) should be fast and direct.
        # Reasoning models otherwise spend the whole token budget thinking and
        # can return empty content.
        extra_body={"reasoning": {"enabled": False}} if role == "utility" else None,
    )
    try:
        response = llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
    except LLMNotConfiguredError:
        raise
    except Exception as exc:
        raise LLMError(f"OpenRouter request failed: {exc}") from exc

    text = _clean_output(_content_to_text(response.content))
    if not text:
        raise LLMError("Model returned an empty response.")
    return text
