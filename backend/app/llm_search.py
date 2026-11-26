"""Fifth ranker: send the cross-encoder's top five to a language model.

The model rewrites the query, says when that query is vague or outside the
support domain, and returns a Pydantic judgment. Low-relevance tickets are
dropped. High, then medium, is the order. The printed score is 0.90 for
high and 0.75 for medium, so the 0.70 cut keeps both and rejects nothing
the model already called relevant.

If the provider cannot be called, or the reply does not validate, the
cross-encoder order is returned unchanged and marked as a fallback. A wrong
key, a credit or spending limit, a rate limit, a network failure, and a
malformed reply all take that path. The request does not fail.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from .cross_encoder_search import INSUFFICIENT
from .llm_client import LanguageModel, LlmError
from .llm_schema import QueryIssue, Relevance, TicketJudgment, strict_json_schema
from .retrieval import empty_result

# high = 0.90 and medium = 0.75, so both clear this cut. low is not shown.
DEFAULT_MIN_SCORE = 0.70

_SCHEMA = strict_json_schema()
_SCORE = {Relevance.high: 0.90, Relevance.medium: 0.75, Relevance.low: 0.40}
_RANK = {Relevance.high: 0, Relevance.medium: 1, Relevance.low: 2}

_SYSTEM = """You judge a new support ticket against at most five historical tickets.
Return only the JSON object required by the schema.

Rewrite the new ticket, subject and description together, into rewritten_query:
one or two clear sentences an agent would file. Keep the customer's facts.
Do not add a product, error, or cause they did not state.

Set query_issue:
- "vague" when there is no concrete symptom (for example "please check" or "it is broken" with nothing else).
- "not_a_ticket" when the text is not a support request.
- "out_of_domain" when it is not about this product's support work: login, SSO, billing, invoices, dashboards, charts, exports, permissions, webhooks, or integrations.
- "none" when it is a usable in-domain ticket, even if the wording is informal.
query_feedback is one sentence explaining the issue. It is empty when query_issue is "none".
When query_issue is not "none", status is "insufficient_match" and matches is empty.

Otherwise compare only the candidates you were given:
- Include a ticket only when its resolution could help. relevance "high" means the same problem. "medium" means related, use with care. "low" means do not use it.
- Omit a ticket that is not relevant. Do not invent ticket ids.
- If the new ticket names a product or system that appears in none of the candidates, status is "insufficient_match" and matches is empty. Shared words such as integration, sync, error, failing, or data are not a match.
- status is "matches_found" only when at least one high or medium ticket remains.
- why_similar, key_differences, resolution_used, and resolution_snippet must come from that ticket. resolution_snippet is a short quote from its resolution notes.
- suggested_next_steps are actions for the agent, drawn from that resolution.
- recommended_action names the best ticket id when there is one, otherwise says there is no safe historical fix.
- customer_reply_draft is a short reply the agent can edit. When status is "insufficient_match", it does not present a neighbor's fix as the fix.
- summary is one or two sentences for the agent. confidence_note says how sure the ranking is, or why it is not a match.
"""


@dataclass
class LlmIndex:
    cross_encoder: Any
    model: LanguageModel

    def search(
        self,
        *,
        subject: str = "",
        description: str = "",
        text: str = "",
        top_n: int = 5,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
        resolved_only: bool = True,
    ) -> dict[str, Any]:
        shortlist_size = max(top_n, 5)
        retrieved = self.cross_encoder.search(
            subject=subject,
            description=description,
            text=text,
            top_n=shortlist_size,
            min_score=min_score,
            category=category,
            resolved_only=resolved_only,
        )
        matches = [dict(hit) for hit in retrieved.get("matches") or []][:5]
        base = {
            "approach": "llm",
            "implemented": True,
            "query_text": retrieved.get("query_text") or "",
            "corrected_query": retrieved.get("corrected_query"),
            "spelling_edits": retrieved.get("spelling_edits") or [],
            "min_score": min_score,
            "model": getattr(self.model, "name", None),
            "matches": matches,
        }
        if not matches:
            result = empty_result(
                "llm",
                base["query_text"],
                min_score,
                INSUFFICIENT,
                corrected_query=base["corrected_query"],
                spelling_edits=base["spelling_edits"],
            )
            result["model"] = base["model"]
            result["llm"] = _empty_llm(INSUFFICIENT)
            return result

        user = _user_prompt(base["query_text"], matches)
        try:
            raw = self.model.complete(system=_SYSTEM, user=user, schema=_SCHEMA)
            judgment = _parse_judgment(raw)
        except (LlmError, ValidationError, ValueError) as exc:
            return _fallback(base, matches, top_n, exc)

        return _apply_judgment(base, matches, judgment, top_n, min_score)


def _user_prompt(query_text: str, matches: list[dict[str, Any]]) -> str:
    lines = [
        "New ticket (subject and description):",
        query_text,
        "",
        "Candidates:",
    ]
    for hit in matches:
        tags = ", ".join(hit.get("tags") or [])
        lines.append(
            "\n".join(
                [
                    f"ticket_id: {hit['ticket_id']}",
                    f"subject: {hit.get('subject') or ''}",
                    f"description: {hit.get('description') or ''}",
                    f"resolution_notes: {hit.get('resolution_notes') or ''}",
                    f"tags: {tags}",
                ]
            )
        )
        lines.append("---")
    return "\n".join(lines)


def _parse_judgment(raw: str) -> TicketJudgment:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        err = ValueError("no json object")
        raise err
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("invalid json") from exc
    if not isinstance(payload, dict):
        raise ValueError("judgment")
    return TicketJudgment.model_validate(payload)


def _apply_judgment(
    base: dict[str, Any],
    matches: list[dict[str, Any]],
    judgment: TicketJudgment,
    top_n: int,
    min_score: float,
) -> dict[str, Any]:
    by_id = {str(hit["ticket_id"]): hit for hit in matches}
    order = {str(hit["ticket_id"]): index for index, hit in enumerate(matches)}
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in judgment.matches:
        ticket_id = item.ticket_id.strip()
        hit = by_id.get(ticket_id)
        if hit is None or ticket_id in seen or item.relevance == Relevance.low:
            continue
        seen.add(ticket_id)
        score = _SCORE[item.relevance]
        hit["cross_encoder_score"] = hit.get("cross_encoder_score", hit.get("score"))
        hit["score"] = score
        hit["llm"] = {
            "relevance": item.relevance.value,
            "why_similar": item.why_similar.strip(),
            "key_differences": item.key_differences.strip(),
            "resolution_used": item.resolution_used.strip(),
            "resolution_snippet": item.resolution_snippet.strip(),
            "suggested_next_steps": [step.strip() for step in item.suggested_next_steps if step.strip()],
        }
        kept.append(hit)
    kept.sort(key=lambda hit: (_RANK[Relevance(hit["llm"]["relevance"])], order[str(hit["ticket_id"])]))

    blocked = judgment.query_issue != QueryIssue.none
    status = judgment.status.value
    if blocked or not kept:
        status = "insufficient_match"
    public = judgment.as_public()
    public["status"] = status
    if blocked and not public["query_feedback"]:
        public["query_feedback"] = _issue_line(judgment.query_issue)

    usable = status == "matches_found" and not blocked
    for hit in kept:
        hit["above_threshold"] = bool(usable and float(hit["score"]) >= min_score)
    kept = kept[:top_n]
    confident = bool(kept) and any(hit["above_threshold"] for hit in kept)
    summary = judgment.summary.strip() or (
        "Insufficient matches." if not usable else "Matches found."
    )
    if not usable and not summary.lower().startswith("insufficient"):
        summary = f"Insufficient matches. {summary}".strip()
    if blocked:
        summary = f"{public['query_feedback']} {summary}".strip()
    public["summary"] = summary
    shown_ids = {str(hit["ticket_id"]) for hit in kept}
    return {
        **base,
        "message": summary,
        "confident": confident,
        "no_good_match": not confident,
        "matches": kept if usable else _as_neighbors(kept),
        "other_matches": [hit for hit in matches if str(hit["ticket_id"]) not in shown_ids],
        "llm": public,
    }


def _as_neighbors(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the model's relevant tickets visible, but not as a recommendation."""
    for hit in matches:
        hit["above_threshold"] = False
    return matches


def _fallback(
    base: dict[str, Any],
    matches: list[dict[str, Any]],
    top_n: int,
    exc: Exception,
) -> dict[str, Any]:
    reason = getattr(exc, "reason", None) or "bad_response"
    if isinstance(exc, ValidationError):
        reason = "bad_response"
    detail = str(exc).strip() or "The language model could not be used."
    summary = f"{detail} Showing the retrieved ranking instead."
    trimmed = matches[:top_n]
    confident = bool(trimmed) and bool(trimmed[0].get("above_threshold"))
    return {
        **base,
        "message": summary,
        "confident": confident,
        "no_good_match": not confident,
        "matches": trimmed,
        "other_matches": matches[top_n:],
        "llm": {
            "status": "matches_found" if confident else "insufficient_match",
            "fallback": True,
            "fallback_reason": reason,
            "summary": summary,
            "rewritten_query": "",
            "query_issue": "none",
            "query_feedback": "",
            "recommended_action": "Use the retrieved order. The language model did not review these tickets.",
            "customer_reply_draft": "",
            "confidence_note": "These scores come from retrieval. They are not a model judgment.",
        },
    }


def _empty_llm(summary: str) -> dict[str, Any]:
    return {
        "status": "insufficient_match",
        "fallback": False,
        "fallback_reason": None,
        "summary": summary,
        "rewritten_query": "",
        "query_issue": "none",
        "query_feedback": "",
        "recommended_action": "",
        "customer_reply_draft": "",
        "confidence_note": "",
    }


def _issue_line(issue: QueryIssue) -> str:
    if issue == QueryIssue.vague:
        return "The query is too vague to match a historical ticket."
    if issue == QueryIssue.not_a_ticket:
        return "The query is not a support ticket."
    if issue == QueryIssue.out_of_domain:
        return "The query is outside the support domain of this history."
    return ""
