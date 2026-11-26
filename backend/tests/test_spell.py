from app.cleaning import clean_tickets, load_tickets_frame
from app.config import settings
from app.search import TfidfIndex


def _corrector():
    raw = load_tickets_frame(settings.tickets_json)
    frame, _report = clean_tickets(raw, source="spell")
    return TfidfIndex.fit(frame).spell


def test_near_misses_map_to_history_words():
    spell = _corrector()
    assert spell.correct_token("logn") == "login"
    assert spell.correct_token("paswrd") == "password"
    assert spell.correct_token("emial") == "email"
    assert spell.correct_token("reseet") == "reset"
    assert spell.correct_token("arives") == "arrives"
    assert spell.correct_token("lnk") == "link"


def test_real_words_and_unfamiliar_names_stay_put():
    spell = _corrector()
    for word in ("space", "portal", "hour", "okta", "snowflake", "idempotency", "isnt", "havent"):
        assert spell.correct_token(word) == word


def test_distant_garble_is_not_pulled_to_an_english_neighbor():
    spell = _corrector()
    assert spell.correct_token("pswrd") == "pswrd"
    assert spell.correct_token("eml") == "eml"
    assert spell.correct_token("lgn") == "lgn"
