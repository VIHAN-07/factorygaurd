"""SQLAlchemy engine, session factory, and schema-initialisation helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import DatabaseConfig, mask_database_url
from src.database.models import Base
from src.logging_config import get_logger

LOGGER = get_logger("database.connection")


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    """Enforce foreign-key constraints on every SQLite connection."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: object, _connection_record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()


def create_db_engine(
    db_config: Optional[DatabaseConfig] = None,
    database_url: Optional[str] = None,
    echo: bool = False,
) -> Engine:
    """Create a configured SQLAlchemy Engine for MySQL or SQLite."""
    url = database_url or (db_config or DatabaseConfig()).build_url()
    safe_url = mask_database_url(url)
    LOGGER.info("Creating database engine for %s", safe_url)

    is_sqlite = url.startswith("sqlite")
    kwargs: dict[str, object] = {"echo": echo, "future": True, "pool_pre_ping": not is_sqlite}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_recycle"] = 1800

    engine = create_engine(url, **kwargs)
    if is_sqlite:
        _enable_sqlite_foreign_keys(engine)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a reusable session factory bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional context manager that commits on success and rolls back on error."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_database_schema(engine: Engine) -> None:
    """Create all FactoryGuard tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)
    LOGGER.info("Database schema initialised (%d tables ensured).", len(Base.metadata.tables))


def verify_connection(engine: Engine) -> bool:
    """Execute a lightweight parameterless health check against the database."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        LOGGER.error("Database connectivity check failed: %s", exc)
        return False
