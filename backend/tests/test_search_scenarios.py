import pandas as pd
import pytest

from app.cleaning import clean_tickets, load_tickets_frame
from app.config import settings
from app.scenarios import SCENARIOS
from app.search import DEFAULT_MIN_SCORE, TfidfIndex
from app.ticket_utils_loader import ticket_utils


@pytest.fixture(scope="module")
def index() -> TfidfIndex:
    raw = load_tickets_frame(settings.tickets_json)
    frame, _report = clean_tickets(raw, source="test")
    return TfidfIndex.fit(frame)


def _ids(result: dict) -> list[str]:
    return [hit["ticket_id"] for hit in result["matches"]]


def _by_id(scenario_id: str) -> dict:
    for scenario in SCENARIOS:
        if scenario["id"] == scenario_id:
            return scenario
    raise KeyError(scenario_id)


def _search(index: TfidfIndex, scenario_id: str, **kwargs) -> dict:
    scenario = _by_id(scenario_id)
    return index.search(
        subject=scenario["subject"],
        description=scenario["description"],
        top_n=kwargs.pop("top_n", 5),
        min_score=kwargs.pop("min_score", DEFAULT_MIN_SCORE),
        **kwargs,
    )


def test_password_email_finds_the_reset_ticket(index: TfidfIndex):
    result = _search(index, "nt1-password-email")
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["confident"] is True
    assert "password reset" in result["matches"][0]["matched_terms"] or "password" in result["matches"][0]["matched_terms"]


def test_blank_chart_finds_the_render_ticket(index: TfidfIndex):
    result = _search(index, "nt2-blank-revenue-chart")
    assert result["matches"][0]["ticket_id"] == "T-1201"
    assert result["confident"] is True


def test_double_charge_finds_the_billing_ticket(index: TfidfIndex):
    result = _search(index, "nt3-double-charge")
    assert result["matches"][0]["ticket_id"] == "T-1303"
    assert result["confident"] is True
    assert result["matches"][0]["resolution_notes"]


def test_snowflake_is_not_a_confident_match(index: TfidfIndex):
    result = _search(index, "nt4-snowflake")
    assert result["no_good_match"] is True
    assert result["confident"] is False
    assert all(hit["score"] < DEFAULT_MIN_SCORE for hit in result["matches"])
    # The lexical neighbors are other integrations, which would be the wrong fix.
    assert result["matches"]
    assert result["matches"][0]["category"] in {"sync", "api"}


def test_paraphrased_sso_misses_the_okta_ticket(index: TfidfIndex):
    result = _search(index, "paraphrase-sso", top_n=10)
    assert result["confident"] is False
    assert result["matches"][0]["ticket_id"] != "T-1002"
    okta = [hit for hit in result["matches"] if hit["ticket_id"] == "T-1002"]
    assert not okta or okta[0]["score"] < 0.15


def test_near_typos_are_corrected_onto_the_password_ticket(index: TfidfIndex):
    result = _search(index, "typos")
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["confident"] is True
    edited = {item["from"]: item["to"] for item in result["spelling_edits"]}
    assert edited["logn"] == "login"
    assert edited["paswrd"] == "password"
    assert edited["emial"] == "email"
    assert edited["reseet"] == "reset"
    assert edited["lnk"] == "link"
    assert "cheked" not in edited
    assert "snowflake" not in edited


def test_far_typos_are_not_rewritten_into_a_confident_match(index: TfidfIndex):
    result = _search(index, "typo-too-far")
    assert result["spelling_edits"] == []
    assert result["confident"] is False
    assert not result["matches"] or result["matches"][0]["ticket_id"] != "T-1001"


def test_negation_keeps_billing_tokens_in_the_ranking(index: TfidfIndex):
    result = _search(index, "negation", top_n=8)
    ids = _ids(result)
    assert "T-1201" in ids
    billing = [hit for hit in result["matches"] if hit["category"] == "billing"]
    assert billing, "billing tickets should survive the word 'not' and still rank"
    chart = next(hit for hit in result["matches"] if hit["ticket_id"] == "T-1201")
    assert any(term in chart["matched_terms"] for term in ("chart", "revenue", "blank", "revenue chart"))


def test_ambiguous_duplicate_surfaces_both_fixes(index: TfidfIndex):
    result = _search(index, "ambiguous-duplicate", top_n=8, min_score=0.0)
    ids = set(_ids(result))
    assert "T-1103" in ids
    assert "T-1303" in ids


def test_boilerplate_stays_under_the_confidence_line(index: TfidfIndex):
    result = _search(index, "boilerplate")
    assert result["confident"] is False
    # The starter overlap scorer ignores IDF, so it looks more sure than TF-IDF.
    assert result["matches"][0]["keyword_overlap"] > result["matches"][0]["score"]


def test_resolution_jargon_is_not_a_confident_symptom_match(index: TfidfIndex):
    result = _search(index, "resolution-jargon")
    assert result["confident"] is False
    if result["matches"] and result["matches"][0]["ticket_id"] == "T-1303":
        assert result["matches"][0]["score"] < DEFAULT_MIN_SCORE


def test_short_login_query_is_a_tight_cluster_not_a_diagnosis(index: TfidfIndex):
    result = _search(index, "short-query")
    assert result["confident"] is False
    top = result["matches"][:3]
    assert all(hit["category"] == "auth" for hit in top)
    assert top[0]["score"] - top[2]["score"] < 0.08
    # ticket_utils scores this 1.0: the single query word occurs in the ticket.
    assert top[0]["keyword_overlap"] == 1.0


def test_plural_misses_the_singular_billing_tag(index: TfidfIndex):
    result = _search(index, "plural-duplicate", top_n=8)
    assert result["confident"] is False
    assert "T-1303" not in _ids(result)


def test_starter_overlap_scores_a_stopword_query_as_perfect():
    """ticket_utils divides by the query size and keeps stop words.

    A one-word query that appears in a long unrelated ticket scores 1.0.
    That is why it is shown as a diagnostic and not used to rank.
    """
    utils = ticket_utils()
    query = utils.normalize_text("the")
    historical = utils.normalize_text(
        "The revenue chart on the dashboard renders as an empty white box"
    )
    assert utils.keyword_overlap_score(query, historical) == 1.0


def test_category_filter_drops_other_areas(index: TfidfIndex):
    subject = "blank chart and an invoice seat problem"
    description = "The dashboard and the billing both look wrong"
    result = index.search(
        subject=subject,
        description=description,
        category="billing",
        top_n=5,
        min_score=0.0,
    )
    assert result["matches"]
    assert all(hit["category"] == "billing" for hit in result["matches"])
    unfiltered = index.search(subject=subject, description=description, top_n=5, min_score=0.0)
    assert any(hit["category"] != "billing" for hit in unfiltered["matches"])


def test_hybrid_is_a_real_ranker_in_the_catalog():
    from app.search import APPROACHES

    assert APPROACHES["hybrid"]["implemented"] is True
    assert APPROACHES["hybrid"]["default_min_score"] > 0


def test_v1_find_top_matches_uses_tfidf():
    utils = ticket_utils()
    history = utils.load_tickets(settings.tickets_json)
    examples = utils.load_tickets(settings.examples_json)
    new = next(ticket for ticket in examples if ticket["ticket_id"] == "NT-1")
    query = f"{new['subject']}\n{new['description']}"
    ranked = utils.find_top_matches(query, history, top_n=5)
    assert [ticket["ticket_id"] for ticket, _score in ranked][0] == "T-1001"
    assert ranked[0][1] >= utils.DEFAULT_MIN_SCORE
    assert len(ranked) == 5
    hidden = dict(history[0], status="open", ticket_id="T-OPEN")
    without_open = utils.find_top_matches(query, [hidden], top_n=5)
    assert without_open == []
    assert utils.find_top_matches("   ", history) == []


def test_empty_frame_search_returns_no_match():
    frame = pd.DataFrame(
        columns=[
            "ticket_id",
            "category",
            "subject",
            "description",
            "resolution_notes",
            "tags",
            "status",
            "created_at",
            "search_text",
        ]
    )
    result = TfidfIndex.fit(frame).search(subject="login", description="cannot")
    assert result["matches"] == []
    assert result["no_good_match"] is True
