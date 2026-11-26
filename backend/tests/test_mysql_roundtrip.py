import pytest
from sqlalchemy.exc import OperationalError

from app.cleaning import clean_tickets, load_tickets_frame
from app.config import settings
from app.db import create_tables, load_frame, make_engine, replace_all, wait_until_ready
from app.search import TfidfIndex


def _engine_or_skip():
    engine = make_engine()
    try:
        wait_until_ready(engine, attempts=3, delay_seconds=0.5)
    except (RuntimeError, OperationalError) as exc:
        pytest.skip(f"MySQL is not reachable: {exc}")
    return engine


def test_cleaned_frame_roundtrips_through_mysql_and_still_ranks():
    engine = _engine_or_skip()
    raw = load_tickets_frame(settings.tickets_json)
    frame, report = clean_tickets(raw, source="integration")
    assert report.output_rows == 40
    create_tables(engine)
    written = replace_all(engine, frame)
    assert written == 40
    stored = load_frame(engine)
    assert len(stored) == 40
    assert set(stored["ticket_id"]) == set(frame["ticket_id"])
    sample = stored.set_index("ticket_id").loc["T-1201"]
    assert "chart" in sample["tags"]
    assert "empty white box" in sample["description"]
    result = TfidfIndex.fit(stored).search(
        subject="Chart shows nothing for the revenue tab",
        description="The revenue chart is an empty white box with no bars.",
    )
    assert result["matches"][0]["ticket_id"] == "T-1201"
    assert result["confident"] is True
