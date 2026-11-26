"""Run the load and pandas cleaning steps, then write MySQL.

Usage (from the backend directory, with the virtualenv active):

    python scripts/load_and_clean.py
    python scripts/load_and_clean.py --demo-dirty
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cleaning import clean_tickets, load_tickets_frame  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import create_tables, make_engine, replace_all, wait_until_ready  # noqa: E402


def dirty_demo_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticket_id": " T-1 ",
                "subject": "  Login   failed ",
                "description": "Cannot   log in",
                "resolution_notes": None,
                "tags": "login, password-reset",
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
                "resolution_notes": "",
                "tags": ["chart"],
                "created_at": "yesterday",
                "status": "resolved",
                "category": "render",
            },
        ]
    )


def print_report(frame: pd.DataFrame, report) -> None:
    print("Cleaning report")
    for line in report.lines():
        print(f"  {line}")
    print("Cleaned rows")
    preview = frame[
        ["ticket_id", "category", "status", "created_at", "subject", "tags"]
    ].copy()
    preview["tags"] = preview["tags"].map(lambda tags: ",".join(tags))
    print(preview.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Load tickets, clean with pandas, write MySQL")
    parser.add_argument(
        "--demo-dirty",
        action="store_true",
        help="Clean an in-memory messy frame and print it. Does not write MySQL.",
    )
    args = parser.parse_args()

    if args.demo_dirty:
        print("Step 1 — build a deliberately messy DataFrame (not the seed file)")
        raw = dirty_demo_frame()
        print(f"  rows={len(raw)} columns={list(raw.columns)}")
        print("Step 2 — clean")
        frame, report = clean_tickets(raw, source="dirty-demo")
        print_report(frame, report)
        print("Step 3 — skipped (--demo-dirty does not write MySQL)")
        return

    path = settings.tickets_json
    print(f"Step 1 — load JSON into a DataFrame from {path}")
    raw = load_tickets_frame(path)
    print(f"  rows={len(raw)} columns={list(raw.columns)}")
    print("Step 2 — clean text, dates, tags, duplicates; build search_text")
    frame, report = clean_tickets(raw, source=str(path))
    print_report(frame, report)
    print(f"Step 3 — write {len(frame)} rows to MySQL at {settings.mysql_host}:{settings.mysql_port}/{settings.mysql_database}")
    engine = make_engine()
    wait_until_ready(engine)
    create_tables(engine)
    written = replace_all(engine, frame)
    print(f"  wrote {written} rows")


if __name__ == "__main__":
    main()
