import pytest

from app.bm25_search import DEFAULT_MIN_SCORE, Bm25Index
from app.cleaning import clean_tickets, load_tickets_frame
from app.config import settings
from app.scenarios import SCENARIOS


@pytest.fixture(scope="module")
def index() -> Bm25Index:
    raw = load_tickets_frame(settings.tickets_json)
    frame, _report = clean_tickets(raw, source="bm25")
    return Bm25Index.fit(frame)


def _scenario(scenario_id: str) -> dict:
    for scenario in SCENARIOS:
        if scenario["id"] == scenario_id:
            return scenario
    raise KeyError(scenario_id)


def _search(index: Bm25Index, scenario_id: str, **kwargs) -> dict:
    scenario = _scenario(scenario_id)
    return index.search(
        subject=scenario["subject"],
        description=scenario["description"],
        top_n=kwargs.pop("top_n", 5),
        min_score=kwargs.pop("min_score", DEFAULT_MIN_SCORE),
        **kwargs,
    )


def test_bm25_scores_are_not_on_the_cosine_scale(index: Bm25Index):
    result = _search(index, "nt1-password-email")
    assert result["approach"] == "bm25"
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["matches"][0]["score"] > 1
    assert result["confident"] is True


def test_blank_chart_and_double_charge(index: Bm25Index):
    assert _search(index, "nt2-blank-revenue-chart")["matches"][0]["ticket_id"] == "T-1201"
    assert _search(index, "nt3-double-charge")["matches"][0]["ticket_id"] == "T-1303"


def test_snowflake_stays_under_the_bm25_cut(index: Bm25Index):
    result = _search(index, "nt4-snowflake")
    assert result["confident"] is False
    assert result["matches"][0]["score"] < DEFAULT_MIN_SCORE
    assert result["matches"][0]["category"] == "sync"


def test_near_typos_still_use_the_shared_corrector(index: Bm25Index):
    result = _search(index, "typos")
    assert result["matches"][0]["ticket_id"] == "T-1001"
    assert result["confident"] is True
    edited = {item["from"]: item["to"] for item in result["spelling_edits"]}
    assert edited["paswrd"] == "password"
    assert edited["logn"] == "login"


def test_far_typos_and_paraphrase_stay_weak(index: Bm25Index):
    far = _search(index, "typo-too-far")
    assert far["confident"] is False
    assert far["spelling_edits"] == []
    paraphrase = _search(index, "paraphrase-sso", top_n=8)
    assert paraphrase["confident"] is False
    assert paraphrase["matches"][0]["ticket_id"] != "T-1002"


def test_negation_and_ambiguous_duplicate(index: Bm25Index):
    negation = _search(index, "negation", top_n=8)
    assert "T-1201" in [hit["ticket_id"] for hit in negation["matches"]]
    assert any(hit["category"] == "billing" for hit in negation["matches"])
    ambiguous = _search(index, "ambiguous-duplicate", top_n=8)
    ids = [hit["ticket_id"] for hit in ambiguous["matches"]]
    assert "T-1103" in ids
    assert "T-1303" in ids
    assert ambiguous["confident"] is False


def test_boilerplate_jargon_and_plural(index: Bm25Index):
    assert _search(index, "boilerplate")["confident"] is False
    assert _search(index, "resolution-jargon")["confident"] is False
    plural = _search(index, "plural-duplicate", top_n=8)
    assert plural["confident"] is False
    assert "T-1303" not in [hit["ticket_id"] for hit in plural["matches"]]


def test_category_filter(index: Bm25Index):
    result = index.search(
        subject="blank chart and an invoice seat problem",
        description="The dashboard and the billing both look wrong",
        category="billing",
        top_n=5,
        min_score=0.0,
    )
    assert result["matches"]
    assert all(hit["category"] == "billing" for hit in result["matches"])
