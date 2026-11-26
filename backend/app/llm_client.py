"""Language-model client used to judge the top retrieval hits.

The ranker talks to `LanguageModel` only. The client is LangChain's
OpenAI-compatible chat model, pointed at whatever completions root and
subscription key are configured. Nothing here is tied to a vendor SDK
session file.

Any failure is an `LlmError` with a `reason`. The ranker catches that and
falls back to the retrieved shortlist. It does not surface a 500.

Environment:
- LLM_COMPLETIONS_URL: API root that serves `/chat/completions`, for example
  `https://host.example/v1`. Required for a live call.
- LLM_SUBSCRIPTION_KEY: bearer key for that endpoint. Required for a live call.
- LLM_MODEL: model name the endpoint expects. Default `gpt-4o-mini`.
"""

from __future__ import annotations

import json
import os
from typing import Protocol

from .env import load_env
from .llm_schema import TicketJudgment

load_env()


class LlmError(RuntimeError):
    """The call cannot be used. `reason` selects the fallback wording."""

    reason = "provider"


class LlmNotConfigured(LlmError):
    """No completions URL or subscription key."""

    reason = "missing_key"


class LanguageModel(Protocol):
    name: str

    def complete(self, *, system: str, user: str, schema: dict | None = None) -> str: ...


class SubscriptionChatClient:
    """LangChain chat client against an OpenAI-compatible completions URL."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model
        self.timeout_s = timeout_s
        self.name = model

    def complete(self, *, system: str, user: str, schema: dict | None = None) -> str:
        if not self.api_key or not self.base_url:
            raise LlmNotConfigured(
                "Set LLM_COMPLETIONS_URL and LLM_SUBSCRIPTION_KEY. "
                "The URL is the API root that serves /chat/completions."
            )
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            err = LlmError("langchain-openai is not installed.")
            err.reason = "provider"
            raise err from exc

        chat = ChatOpenAI(
            model=self.model_id,
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers={"api-key": self.api_key},
            timeout=self.timeout_s,
            temperature=0,
        )
        messages = [SystemMessage(content=system.strip()), HumanMessage(content=user.strip())]
        try:
            if schema is None:
                response = chat.invoke(messages)
                content = response.content
                if isinstance(content, str) and content.strip():
                    return content.strip()
                err = LlmError("The language model returned no text.")
                err.reason = "bad_response"
                raise err
            structured = chat.with_structured_output(TicketJudgment)
            result = structured.invoke(messages)
        except LlmError:
            raise
        except Exception as exc:
            raise _from_provider(exc, secret=self.api_key) from exc
        if isinstance(result, TicketJudgment):
            return result.model_dump_json()
        if isinstance(result, dict):
            return json.dumps(result)
        err = LlmError("The language model returned an unexpected judgment.")
        err.reason = "bad_response"
        raise err


def build_language_model() -> LanguageModel:
    return SubscriptionChatClient(
        base_url=os.getenv("LLM_COMPLETIONS_URL", "").strip(),
        api_key=os.getenv("LLM_SUBSCRIPTION_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
    )


def _from_provider(exc: Exception, *, secret: str = "") -> LlmError:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    name = exc.__class__.__name__
    detail = _redact(str(exc).strip().replace("\n", " "), secret)[:180]
    if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        err = LlmError("The completions endpoint rejected the subscription key.")
        err.reason = "unauthorized"
        return err
    if status == 429 or "RateLimit" in name:
        err = LlmError("The completions endpoint rate-limited the call.")
        err.reason = "rate_limit"
        return err
    if status in (408, 504) or "Timeout" in name or "Connection" in name or "ConnectError" in name:
        err = LlmError(f"The completions endpoint could not be reached ({name}).")
        err.reason = "network"
        return err
    if status in (402,):
        err = LlmError("The completions endpoint refused the call for billing or quota.")
        err.reason = "credits"
        return err
    err = LlmError(f"The language model call failed ({name}). {detail}".strip())
    err.reason = "provider"
    return err


def _redact(text: str, secret: str) -> str:
    """Drop the subscription key if a provider error echoes the request."""
    if secret and secret in text:
        text = text.replace(secret, "[redacted]")
    return text
