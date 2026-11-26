"""Structured judgment the language model must return.

The ranker validates this with Pydantic. The same model is flattened into
the JSON schema sent to the provider, so a new field is both parsed and
requested. The completions client sends this model through LangChain.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MatchStatus(str, Enum):
    matches_found = "matches_found"
    insufficient_match = "insufficient_match"


class QueryIssue(str, Enum):
    none = "none"
    vague = "vague"
    not_a_ticket = "not_a_ticket"
    out_of_domain = "out_of_domain"


class Relevance(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class TicketMatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ticket_id: str
    relevance: Relevance
    why_similar: str
    key_differences: str
    resolution_used: str
    resolution_snippet: str
    suggested_next_steps: list[str] = Field(default_factory=list)


class TicketJudgment(BaseModel):
    """Agent-facing judgment. Extra keys from the model are ignored."""

    model_config = ConfigDict(extra="ignore")

    status: MatchStatus
    summary: str
    rewritten_query: str = ""
    query_issue: QueryIssue = QueryIssue.none
    query_feedback: str = ""
    matches: list[TicketMatch] = Field(default_factory=list)
    recommended_action: str = ""
    customer_reply_draft: str = ""
    confidence_note: str = ""

    def as_public(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "fallback": False,
            "fallback_reason": None,
            "summary": self.summary,
            "rewritten_query": self.rewritten_query,
            "query_issue": self.query_issue.value,
            "query_feedback": self.query_feedback,
            "recommended_action": self.recommended_action,
            "customer_reply_draft": self.customer_reply_draft,
            "confidence_note": self.confidence_note,
        }


def strict_json_schema() -> dict[str, Any]:
    """Object schema with every field required and no extra keys.

    Provider structured-output modes reject optional properties and `$ref`.
    Nested models are inlined.
    """
    schema = TicketJudgment.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = str(node["$ref"]).rsplit("/", 1)[-1]
            return resolve(dict(defs[name]))
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("title", "default", "description"):
                continue
            cleaned[key] = resolve(value) if isinstance(value, (dict, list)) else value
        if cleaned.get("type") == "object" or "properties" in cleaned:
            properties = cleaned.get("properties") or {}
            cleaned["properties"] = properties
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(properties)
        if cleaned.get("type") == "array" and "items" in cleaned:
            cleaned["items"] = resolve(cleaned["items"])
        return cleaned

    resolved = resolve(schema)
    if not isinstance(resolved, dict):
        raise TypeError("judgment schema did not resolve to an object")
    return resolved
