from pathlib import Path

import pandas as pd

from app.cleaning import clean_tickets, load_tickets_frame
from app.config import settings


def test_seed_file_cleans_without_dropping_rows():
    raw = load_tickets_frame(settings.tickets_json)
    frame, report = clean_tickets(raw, source=str(settings.tickets_json))
    assert report.input_rows == 40
    assert report.dropped_missing == 0
    assert report.dropped_duplicate == 0
    assert report.unparseable_dates == 0
    assert report.blank_resolutions == 0
    assert report.output_rows == 40
    assert frame["ticket_id"].is_unique
    reset = frame.set_index("ticket_id").loc["T-1001"]
    # "case-sensitive" and "all caps" appear only in that ticket's resolution.
    assert "case-sensitive" not in reset["search_text"].lower()
    assert "all caps" not in reset["search_text"].lower()
    assert reset["search_text"].startswith(f"{reset['subject']}\n{reset['subject']}\n")


def test_dirty_rows_are_collapsed_deduped_and_typed():
    raw = pd.DataFrame(
        [
            {
                "ticket_id": " T-1 ",
                "subject": "  Login   failed ",
                "description": "Cannot   log in",
                "resolution_notes": None,
                "tags": "login, password-reset, login",
                "created_at": "2025-01-01",
                "status": "resolved",
                "category": "auth",
            },
            {
                "ticket_id": "T-1",
                "subject": "Login failed",
                "description": "Cannot log in after reset",
                "resolution_notes": "Fixed the token display.",
                "tags": "login, email",
                "created_at": "2025-02-01",
                "status": "resolved",
                "category": "auth",
            },
            {
                "ticket_id": "T-2",
                "subject": "",
                "description": "missing subject",
                "resolution_notes": "",
                "tags": [],
                "created_at": "not-a-date",
                "status": "open",
                "category": "auth",
            },
            {
                "ticket_id": "T-3",
                "subject": "Blank chart",
                "description": "Revenue chart empty",
                "resolution_notes": "   ",
                "tags": ["Chart", "chart"],
                "created_at": "yesterday",
                "status": "resolved",
                "category": "render",
            },
        ]
    )
    frame, report = clean_tickets(raw, source="unit")
    assert report.dropped_missing == 1
    assert report.dropped_duplicate == 1
    assert report.unparseable_dates == 2
    assert report.tags_coerced_from_string == 1
    assert report.output_rows == 2
    kept = frame.set_index("ticket_id")
    assert kept.loc["T-1", "description"] == "Cannot log in after reset"
    assert kept.loc["T-1", "tags"] == ["login", "email"]
    assert kept.loc["T-1", "created_at"].isoformat() == "2025-02-01"
    assert kept.loc["T-3", "resolution_notes"] == ""
    assert kept.loc["T-3", "tags"] == ["chart"]
    assert kept.loc["T-3", "created_at"] is None


def test_examples_file_loads_four_queries():
    path = Path(settings.examples_json)
    frame = load_tickets_frame(path)
    assert list(frame["ticket_id"]) == ["NT-1", "NT-2", "NT-3", "NT-4"]
