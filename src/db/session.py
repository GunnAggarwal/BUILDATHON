"""
JEDAI Database Session Management

Provides engine creation, table initialisation, and a context-managed
session factory for SQLAlchemy 2.0.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.constants import DEFAULT_DB_PATH
from src.db.models import Base
from src.utils.logger import get_logger

log = get_logger(__name__)


def get_engine(db_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine.

    Args:
        db_url: Full SQLAlchemy database URL.  When ``None`` the default
            SQLite path from :data:`src.core.constants.DEFAULT_DB_PATH`
            is used.

    Returns:
        A :class:`sqlalchemy.Engine` instance.
    """
    if db_url is None:
        # Ensure the data directory exists
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        db_url = f"sqlite:///{DEFAULT_DB_PATH}"

    engine = create_engine(
        db_url,
        echo=False,
        pool_pre_ping=True,
        # SQLite-specific: allow multi-threaded access
        connect_args={"check_same_thread": False} if "sqlite" in db_url else {},
    )
    log.info("db_engine_created", url=db_url)
    return engine


def init_db(engine: Engine) -> None:
    """Create all tables defined by the ORM models.

    This is safe to call multiple times — existing tables are not
    recreated or modified.

    Args:
        engine: The SQLAlchemy engine to bind.
    """
    Base.metadata.create_all(bind=engine)
    log.info("db_tables_initialised")


@contextmanager
def get_session(engine: Engine) -> Generator[Session, None, None]:
    """Yield a transactional :class:`Session` that commits on success.

    On exception the transaction is rolled back and the error re-raised.

    Args:
        engine: The SQLAlchemy engine to bind.

    Yields:
        A :class:`sqlalchemy.orm.Session`.
    """
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        log.error("db_session_rollback", exc_info=True)
        raise
    finally:
        session.close()
