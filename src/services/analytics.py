"""SQL analytics loader and executor over the curated `sql/analytics.sql` library."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from src.logging_config import get_logger

LOGGER = get_logger("services.analytics")

QUERY_HEADER_PATTERN = re.compile(r"^--\s*@query:\s*([a-zA-Z0-9_]+)\s*\|\s*(.+)$")


@dataclass(frozen=True)
class NamedSQLQuery:
    """Single curated read-only analytical SQL query parsed from analytics.sql."""

    slug: str
    title: str
    sql: str


def load_named_sql_queries(sql_file: Path) -> list[NamedSQLQuery]:
    """Parse `-- @query: slug | title` blocks from a trusted local SQL file."""
    if not sql_file.exists():
        raise FileNotFoundError(f"SQL analytics file not found: {sql_file}")

    raw_text = sql_file.read_text(encoding="utf-8")
    queries: list[NamedSQLQuery] = []
    current_slug: str | None = None
    current_title: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current_slug and current_title:
            statement = "\n".join(buffer).strip().rstrip(";").strip()
            if statement:
                queries.append(NamedSQLQuery(slug=current_slug, title=current_title, sql=statement))

    for line in raw_text.splitlines():
        match = QUERY_HEADER_PATTERN.match(line.strip())
        if match:
            flush()
            current_slug = match.group(1)
            current_title = match.group(2).strip()
            buffer = []
            continue
        if current_slug is not None:
            buffer.append(line)
    flush()
    return queries


def run_analytics_query(engine: Engine, query: NamedSQLQuery) -> pd.DataFrame:
    """Execute one trusted read-only SELECT/WITH statement safely."""
    first_token = query.sql.lstrip().split(None, 1)[0].upper() if query.sql.strip() else ""
    if first_token not in ("SELECT", "WITH"):
        raise ValueError(
            f"Refusing to execute non-read-only query '{query.slug}' starting with '{first_token}'."
        )
    with engine.connect() as conn:
        return pd.read_sql_query(text(query.sql), conn)


def run_all_analytics_queries(
    engine: Engine, sql_file: Path
) -> dict[str, dict[str, Any]]:
    """Run every curated query in ``sql_file`` and capture rows + preview metadata."""
    queries = load_named_sql_queries(sql_file)
    results: dict[str, dict[str, Any]] = {}
    for q in queries:
        df = run_analytics_query(engine, q)
        results[q.slug] = {
            "title": q.title,
            "row_count": int(len(df)),
            "columns": list(df.columns),
            "preview": df.head(10).to_dict(orient="records"),
        }
        LOGGER.info("Executed SQL query %-38s rows=%d", q.slug, len(df))
    return results
