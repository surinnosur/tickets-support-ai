"""Load ticket JSON and clean it with pandas before it is stored or indexed.

The seed file is already tidy. The steps still run so a messier export
(blank ids, duplicate ids, tag strings, bad dates) fails in a predictable way.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


TEXT_COLUMNS = (
    "ticket_id",
    "subject",
    "description",
    "resolution_notes",
    "category",
    "status",
)


@dataclass
class CleaningReport:
    source: str
    input_rows: int
    dropped_missing: int
    dropped_duplicate: int
    blank_resolutions: int
    unparseable_dates: int
    tags_coerced_from_string: int
    output_rows: int

    def lines(self) -> list[str]:
        return [
            f"source: {self.source or '(dataframe)'}",
            f"input rows: {self.input_rows}",
            f"dropped missing ticket_id/subject/description: {self.dropped_missing}",
            f"dropped duplicate ticket_id (kept latest created_at): {self.dropped_duplicate}",
            f"unparseable created_at values: {self.unparseable_dates}",
            f"tag fields coerced from a comma-separated string: {self.tags_coerced_from_string}",
            f"output rows with an empty resolution: {self.blank_resolutions}",
            f"output rows: {self.output_rows}",
        ]

    def as_dict(self) -> dict:
        return asdict(self)


def load_tickets_frame(path: Path) -> pd.DataFrame:
    """Load `{tickets: [...]}` or `{new_tickets: [...]}` into a DataFrame.

    pandas.read_json would treat the wrapper object as one row. The list
    of tickets is extracted first, then DataFrame.from_records builds columns.
    """
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("tickets") or payload.get("new_tickets") or []
    else:
        raise ValueError(f"Unsupported JSON root in {path}")
    if not isinstance(records, list):
        raise ValueError(f"Ticket list in {path} is not a list")
    if not records:
        return pd.DataFrame(columns=list(TEXT_COLUMNS) + ["tags", "created_at"])
    return pd.DataFrame.from_records(records)


def _collapse(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_tags(value: object) -> tuple[list[str], bool]:
    coerced = False
    if isinstance(value, list):
        items = value
    elif value is None or (isinstance(value, float) and math.isnan(value)):
        items = []
    else:
        try:
            if pd.isna(value):
                items = []
            elif isinstance(value, str):
                coerced = bool(value.strip())
                items = re.split(r"[,|]", value) if value.strip() else []
            else:
                items = [value]
        except (TypeError, ValueError):
            items = []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        token = re.sub(r"[^a-z0-9\-]+", "", str(item).strip().lower())
        if token and token not in seen:
            seen.add(token)
            cleaned.append(token)
    return cleaned, coerced


def build_search_text(subject: str, description: str, tags: list[str]) -> str:
    # Subject is repeated so title terms outweigh a long description.
    # Resolution notes are excluded: a new ticket has no resolution yet, and
    # matching on another ticket's fix retrieves the wrong kind of similarity.
    tag_text = " ".join(tag.replace("-", " ") for tag in tags)
    return f"{subject}\n{subject}\n{description}\n{tag_text}".strip()


def clean_tickets(df: pd.DataFrame, source: str = "") -> tuple[pd.DataFrame, CleaningReport]:
    frame = df.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    input_rows = int(len(frame))

    for column in TEXT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].map(_collapse)

    if "created_at" not in frame.columns:
        raw_dates = pd.Series([pd.NA] * len(frame), index=frame.index)
    else:
        raw_dates = frame["created_at"]
    nonempty_date = raw_dates.map(lambda value: _collapse(value) != "")
    parsed_dates = pd.to_datetime(raw_dates, errors="coerce", utc=False)
    unparseable_dates = int((nonempty_date & parsed_dates.isna()).sum())
    frame["_created"] = parsed_dates

    required_ok = (
        frame["ticket_id"].ne("") & frame["subject"].ne("") & frame["description"].ne("")
    )
    dropped_missing = int((~required_ok).sum())
    frame = frame.loc[required_ok].copy()
    frame["_order"] = range(len(frame))
    before_dedupe = len(frame)
    frame = frame.sort_values(["_created", "_order"], na_position="first").drop_duplicates(
        "ticket_id", keep="last"
    )
    dropped_duplicate = int(before_dedupe - len(frame))

    tags_coerced = 0
    tag_lists: list[list[str]] = []
    tag_source = frame["tags"] if "tags" in frame.columns else pd.Series([None] * len(frame), index=frame.index)
    for value in tag_source.tolist():
        tags, coerced = _normalize_tags(value)
        tags_coerced += int(coerced)
        tag_lists.append(tags)
    frame = frame.drop(columns=[column for column in ("tags", "_order") if column in frame.columns])
    frame["tags"] = tag_lists
    frame["created_at"] = frame["_created"].dt.date
    frame = frame.drop(columns=["_created"])
    frame["created_at"] = frame["created_at"].where(frame["created_at"].notna(), None)

    blank_resolutions = int(frame["resolution_notes"].eq("").sum())
    frame["search_text"] = [
        build_search_text(subject, description, tags)
        for subject, description, tags in zip(
            frame["subject"], frame["description"], frame["tags"], strict=True
        )
    ]
    frame = frame.reset_index(drop=True)

    report = CleaningReport(
        source=source,
        input_rows=input_rows,
        dropped_missing=dropped_missing,
        dropped_duplicate=dropped_duplicate,
        blank_resolutions=blank_resolutions,
        unparseable_dates=unparseable_dates,
        tags_coerced_from_string=tags_coerced,
        output_rows=int(len(frame)),
    )
    return frame, report
