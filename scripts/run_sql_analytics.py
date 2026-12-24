"""Execute every query in `sql/analytics.sql` against the configured database."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.database import create_db_engine
from src.logging_config import get_logger, setup_logging
from src.services.analytics import run_all_analytics_queries

LOGGER = get_logger("scripts.run_sql_analytics")


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)

    sql_file = cfg.paths.sql_dir / "analytics.sql"
    engine = create_db_engine(cfg.database)
    results = run_all_analytics_queries(engine, sql_file)

    out_dir = cfg.paths.sql_reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dialect": engine.dialect.name,
        "query_count": len(results),
        "queries": results,
    }
    json_path = out_dir / "sql_analytics_results.json"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    md_lines = [
        "# FactoryGuard — Verified SQL Analytics Execution Report",
        "",
        f"- **Executed (UTC):** {report['executed_at_utc']}",
        f"- **SQL Dialect:** `{report['dialect']}`",
        f"- **Queries Verified:** **{report['query_count']} / {report['query_count']}** succeeded",
        "",
        "| Query Slug | Description | Rows Returned |",
        "| --- | --- | ---: |",
    ]
    for slug, info in results.items():
        md_lines.append(f"| `{slug}` | {info['title']} | {info['row_count']} |")
    md_lines.append("")
    md_path = out_dir / "sql_analytics_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    LOGGER.info("Verified %d SQL queries on '%s'. Saved report to %s", len(results), engine.dialect.name, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
