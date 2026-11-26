"""The language-model judge, with a stub client. No network."""

import json

import pytest

from app.llm_client import LlmError, LlmNotConfigured, SubscriptionChatClient, _from_provider
from app.llm_schema import strict_json_schema
from app.llm_search import INSUFFICIENT, LlmIndex


class _Cross:
    def __init__(self, matches: list[dict] | None = None) -> None:
        self.matches = matches if matches is not None else [
            _hit("T-1001", "Password reset email not received", 0.99, above=True),
            _hit("T-1004", "Account locked after failed logins", 0.4, above=False),
            _hit("T-1301", "Invoice shows the wrong seat count", 0.2, above=False),
        ]

    def search(self, **_kwargs) -> dict:
        return {
            "query_text": "Can't log in, password reset email never arrives",
            "corrected_query": "Can't log in, password reset email never arrives",
            "spelling_edits": [],
            "matches": [dict(hit) for hit in self.matches],
        }


class _Model:
    name = "stub"

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[str] = []
        self.schema: dict | None = None

    def complete(self, *, system: str, user: str, schema: dict | None = None) -> str:
        self.calls.append(user)
        self.schema = schema
        assert "rewritten_query" in system
        return json.dumps(self.payload)


def _hit(ticket_id: str, subject: str, score: float, *, above: bool) -> dict:
    return {
        "ticket_id": ticket_id,
        "score": score,
        "cross_encoder_score": score,
        "above_threshold": above,
        "keyword_overlap": 0.2,
        "category": "auth",
        "subject": subject,
        "description": subject,
        "resolution_notes": "Checked the mail link.",
        "tags": ["login"],
        "status": "resolved",
        "created_at": "2025-10-01",
        "matched_terms": ["password"],
    }


def _judgment(**overrides) -> dict:
    body = {
        "status": "matches_found",
        "summary": "Same password-reset email bug.",
        "rewritten_query": "The customer cannot log in because the password reset email never arrives.",
        "query_issue": "none",
        "query_feedback": "",
        "matches": [
            {
                "ticket_id": "T-1004",
                "relevance": "medium",
                "why_similar": "Both block a login.",
                "key_differences": "This ticket is a lockout, not a missing email.",
                "resolution_used": "Waited out the lock and reset the password.",
                "resolution_snippet": "Checked the mail link.",
                "suggested_next_steps": ["Ask when the lock started"],
            },
            {
                "ticket_id": "T-1001",
                "relevance": "high",
                "why_similar": "The reset email never arrives.",
                "key_differences": "None material.",
                "resolution_used": "Sent a fresh reset link and checked spam.",
                "resolution_snippet": "Checked the mail link.",
                "suggested_next_steps": ["Confirm the reset email arrived", "Check spam"],
            },
            {
                "ticket_id": "T-1301",
                "relevance": "low",
                "why_similar": "Not the same problem.",
                "key_differences": "Billing, not login.",
                "resolution_used": "",
                "resolution_snippet": "",
                "suggested_next_steps": [],
            },
            {
                "ticket_id": "T-9999",
                "relevance": "high",
                "why_similar": "Invented id.",
                "key_differences": "",
                "resolution_used": "",
                "resolution_snippet": "",
                "suggested_next_steps": [],
            },
        ],
        "recommended_action": "Start with T-1001.",
        "customer_reply_draft": "We can send a fresh reset link.",
        "confidence_note": "High confidence. The email symptom matches T-1001.",
    }
    body.update(overrides)
    return body


def test_model_keeps_high_then_medium_and_drops_the_rest():
    model = _Model(_judgment())
    result = LlmIndex(_Cross(), model).search(subject="reset email", description="never arrives")
    assert result["approach"] == "llm"
    assert result["confident"] is True
    assert result["llm"]["status"] == "matches_found"
    assert result["llm"]["rewritten_query"].startswith("The customer cannot log in")
    assert [hit["ticket_id"] for hit in result["matches"]] == ["T-1001", "T-1004"]
    top = result["matches"][0]
    assert top["score"] == 0.9
    assert top["llm"]["relevance"] == "high"
    assert top["llm"]["why_similar"].startswith("The reset email")
    assert top["llm"]["suggested_next_steps"] == ["Confirm the reset email arrived", "Check spam"]
    assert result["matches"][1]["score"] == 0.75
    assert result["matches"][1]["above_threshold"] is True
    assert result["llm"]["recommended_action"] == "Start with T-1001."
    assert model.schema is not None
    assert model.schema["additionalProperties"] is False
    assert "rewritten_query" in model.schema["required"]


def test_low_only_is_insufficient_matches():
    model = _Model(
        _judgment(
            status="matches_found",
            summary="Nothing is the same problem.",
            matches=[
                {
                    "ticket_id": "T-1001",
                    "relevance": "low",
                    "why_similar": "Only the word login overlaps.",
                    "key_differences": "Different failure.",
                    "resolution_used": "",
                    "resolution_snippet": "",
                    "suggested_next_steps": [],
                }
            ],
        )
    )
    result = LlmIndex(_Cross(), model).search(subject="Snowflake", description="failing")
    assert result["confident"] is False
    assert result["no_good_match"] is True
    assert result["llm"]["status"] == "insufficient_match"
    assert result["matches"] == []
    assert result["message"].startswith("Insufficient matches")


def test_vague_query_is_reported_and_not_a_match():
    model = _Model(
        _judgment(
            status="matches_found",
            query_issue="vague",
            query_feedback="The note says to check something, but not what is failing.",
            summary="Not enough to choose a playbook.",
        )
    )
    result = LlmIndex(_Cross(), model).search(subject="please check", description="")
    assert result["confident"] is False
    assert result["llm"]["query_issue"] == "vague"
    assert "too vague" in result["llm"]["query_feedback"] or "check something" in result["llm"]["query_feedback"]
    assert result["matches"]
    assert all(hit["above_threshold"] is False for hit in result["matches"])
    assert "T-1301" not in {hit["ticket_id"] for hit in result["matches"]}


def test_out_of_domain_is_insufficient():
    model = _Model(
        _judgment(
            status="insufficient_match",
            query_issue="out_of_domain",
            query_feedback="This asks for a recipe, which these tickets do not cover.",
            summary="Outside the support history.",
            matches=[],
            recommended_action="Do not use a historical resolution.",
        )
    )
    result = LlmIndex(_Cross(), model).search(subject="banana bread", description="recipe")
    assert result["llm"]["status"] == "insufficient_match"
    assert result["llm"]["query_issue"] == "out_of_domain"
    assert result["matches"] == []
    assert result["confident"] is False


def _credited() -> LlmError:
    exc = LlmError("The completions endpoint refused the call for billing or quota.")
    exc.reason = "credits"
    return exc


def _reasoned(message: str, reason: str) -> LlmError:
    exc = LlmError(message)
    exc.reason = reason
    return exc


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (LlmNotConfigured("Set LLM_COMPLETIONS_URL and LLM_SUBSCRIPTION_KEY."), "missing_key"),
        (_credited(), "credits"),
        (_reasoned("The completions endpoint rate-limited the call.", "rate_limit"), "rate_limit"),
        (_reasoned("The completions endpoint could not be reached.", "network"), "network"),
        (ValueError("no json object"), "bad_response"),
    ],
)
def test_provider_failures_fall_back_to_the_cross_encoder(exc: Exception, reason: str):
    class _Down:
        name = "subscription-chat"

        def complete(self, *, system: str, user: str, schema: dict | None = None) -> str:
            raise exc

    result = LlmIndex(_Cross(), _Down()).search(subject="login", description="email")
    assert result["llm"]["fallback"] is True
    assert result["llm"]["fallback_reason"] == reason
    assert result["llm"]["rewritten_query"] == ""
    assert "retrieved ranking" in result["message"]
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["matches"][0]["above_threshold"] is True
    assert result["confident"] is True
    assert "llm" not in result["matches"][0]


def test_empty_shortlist_does_not_call_the_model():
    model = _Model(_judgment())
    result = LlmIndex(_Cross([]), model).search(subject="login", description="email")
    assert result["matches"] == []
    assert result["message"] == INSUFFICIENT
    assert result["llm"]["status"] == "insufficient_match"
    assert model.calls == []


def test_fenced_json_validates():
    raw = "```json\n" + json.dumps(_judgment()) + "\n```"
    model = _Model({})
    model.complete = lambda **_kwargs: raw  # type: ignore[method-assign]
    # _Model.complete is replaced, so build a tiny client.
    class _Fenced:
        name = "stub"

        def complete(self, *, system: str, user: str, schema: dict | None = None) -> str:
            return raw

    result = LlmIndex(_Cross(), _Fenced()).search(subject="reset", description="email")
    assert result["matches"][0]["ticket_id"] == "T-1001"


def test_schema_matches_the_response_contract():
    schema = strict_json_schema()
    assert schema["properties"]["status"]["enum"] == ["matches_found", "insufficient_match"]
    match = schema["properties"]["matches"]["items"]
    assert match["properties"]["relevance"]["enum"] == ["high", "medium", "low"]
    assert "why_similar" in match["required"]
    assert "suggested_next_steps" in match["required"]
    assert match["additionalProperties"] is False


def test_missing_subscription_does_not_call_the_network():
    client = SubscriptionChatClient(base_url="", api_key="", model="gpt-4o-mini")
    with pytest.raises(LlmNotConfigured, match="LLM_COMPLETIONS_URL"):
        client.complete(system="s", user="u", schema={"type": "object"})


def test_provider_error_does_not_echo_the_subscription_key():
    secret = "sk-test-subscription-key"
    err = _from_provider(Exception(f"rejected {secret} in the request"), secret=secret)
    assert secret not in str(err)
    assert "[redacted]" in str(err)


def test_provider_errors_map_to_fallback_reasons():
    class _Rate(Exception):
        status_code = 429

    class _Down(Exception):
        pass

    _Down.__name__ = "APIConnectionError"
    assert _from_provider(_Rate()).reason == "rate_limit"
    assert _from_provider(_Down("timed out")).reason == "network"
