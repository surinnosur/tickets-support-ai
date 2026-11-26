"""MySQL is the system of record. The TF-IDF matrix is rebuilt from it."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pandas as pd
from sqlalchemy import Column, Date, DateTime, MetaData, String, Table, Text, create_engine, select, text
from sqlalchemy.dialects.mysql import JSON
from sqlalchemy.engine import Engine

from .cleaning import CleaningReport, clean_tickets, load_tickets_frame
from .config import Settings, settings

metadata = MetaData()

tickets_table = Table(
    "tickets",
    metadata,
    Column("ticket_id", String(64), primary_key=True),
    Column("category", String(64), nullable=False),
    Column("subject", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("resolution_notes", Text, nullable=False),
    Column("tags", JSON, nullable=False),
    Column("created_at", Date, nullable=True),
    Column("status", String(32), nullable=False),
    Column("search_text", Text, nullable=False),
    Column("loaded_at", DateTime, nullable=False),
)


def make_engine(cfg: Settings | None = None) -> Engine:
    cfg = cfg or settings
    return create_engine(
        cfg.sqlalchemy_url,
        pool_pre_ping=True,
        future=True,
        connect_args={"connect_timeout": 3},
    )


def wait_until_ready(engine: Engine, attempts: int = 30, delay_seconds: float = 2.0) -> None:
    import time

    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return
        except Exception as exc:  # connection refused while the container boots
            last_error = exc
            time.sleep(delay_seconds)
    raise RuntimeError(f"MySQL did not become ready: {last_error}")


def create_tables(engine: Engine) -> None:
    metadata.create_all(engine)


def replace_all(engine: Engine, frame: pd.DataFrame) -> int:
    rows = _rows(frame)
    with engine.begin() as connection:
        connection.execute(tickets_table.delete())
        if rows:
            connection.execute(tickets_table.insert(), rows)
    return len(rows)


def count_tickets(engine: Engine) -> int:
    with engine.connect() as connection:
        value = connection.execute(text("SELECT COUNT(*) FROM tickets")).scalar_one()
    return int(value)


def load_frame(engine: Engine) -> pd.DataFrame:
    query = select(tickets_table)
    frame = pd.read_sql(query, engine)
    if frame.empty:
        return frame
    frame["tags"] = frame["tags"].map(_decode_tags)
    return frame


def seed_if_empty(engine: Engine, cfg: Settings | None = None) -> CleaningReport | None:
    """Load the seed JSON only when the table has no rows."""
    cfg = cfg or settings
    if count_tickets(engine) > 0:
        return None
    return reload_from_json(engine, cfg)


def reload_from_json(engine: Engine, cfg: Settings | None = None) -> CleaningReport:
    cfg = cfg or settings
    path = cfg.tickets_json
    raw = load_tickets_frame(path)
    frame, report = clean_tickets(raw, source=str(path))
    replace_all(engine, frame)
    return report


def _rows(frame: pd.DataFrame) -> list[dict]:
    loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)
    rows: list[dict] = []
    for record in frame.to_dict(orient="records"):
        created = record.get("created_at")
        if isinstance(created, datetime):
            created = created.date()
        elif isinstance(created, str):
            created = date.fromisoformat(created[:10])
        elif created is not None and not isinstance(created, date):
            try:
                if pd.isna(created):
                    created = None
            except (TypeError, ValueError):
                created = None
        rows.append(
            {
                "ticket_id": record["ticket_id"],
                "category": record.get("category") or "",
                "subject": record.get("subject") or "",
                "description": record.get("description") or "",
                "resolution_notes": record.get("resolution_notes") or "",
                "tags": list(record.get("tags") or []),
                "created_at": created,
                "status": record.get("status") or "",
                "search_text": record.get("search_text") or "",
                "loaded_at": loaded_at,
            }
        )
    return rows


def _decode_tags(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        decoded = json.loads(value)
        if isinstance(decoded, list):
            return [str(item) for item in decoded]
    return []
