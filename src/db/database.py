"""
database.py

SQLAlchemy setup for PostgreSQL.  Override DATABASE_URL in .env.
"""

import os
import sqlite3
import threading
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from src.demo_data import is_demo_mode

# How long a demo request waits for the database while another request is using it (the startup-scan and
# Scan-button endpoints hold it for a few seconds).  Past this, the request fails instead of hanging.
DEMO_DB_WAIT_SECONDS = 120


class _DemoConnection(sqlite3.Connection):
    """The demo's single in-memory database connection.

    close() is ignored: closing an in-memory database discards it, and SQLAlchemy closes the connections it
    invalidates or disposes.  The database lives exactly as long as the process.
    """

    def close(self) -> None:          # noqa: D401 - deliberately a no-op
        pass


_demo_connection = None
_demo_connection_lock = threading.Lock()


def _demo_database_connection() -> sqlite3.Connection:
    """The one connection to the demo's in-memory SQLite database (created on first use).

    No file is ever opened: ":memory:" has no database file, its rollback journal is kept in memory, and
    temp_store = MEMORY keeps temporary tables and sort spills in memory too.
    """
    global _demo_connection
    with _demo_connection_lock:
        if _demo_connection is None:
            conn = sqlite3.connect(":memory:", check_same_thread=False, factory=_DemoConnection)
            conn.execute("PRAGMA temp_store = MEMORY")
            _demo_connection = conn
        return _demo_connection


# Default to SQLite so the app runs stand-alone without PostgreSQL/Redis.
# Override DATABASE_URL in .env to use PostgreSQL.
# Demo mode never uses DATABASE_URL (it refuses to start if one is set, see src/demo_data.py) and never a
# database file: an in-memory database, owned by the API process, rebuilt from the demo fixtures at startup.
#
# Concurrency: there is ONE connection, and the pool hands it to one session at a time (pool_size=1, no
# overflow).  Overlapping requests therefore queue for it instead of sharing it, so one request's transaction
# can never commit or roll back another's; whatever a session leaves uncommitted is rolled back when it
# returns the connection.  check_same_thread=False is safe only because of this serialization.
if is_demo_mode():
    DATABASE_URL = "sqlite://"
    engine = create_engine(DATABASE_URL, future=True, creator=_demo_database_connection, poolclass=QueuePool,
                           pool_size=1, max_overflow=0, pool_timeout=DEMO_DB_WAIT_SECONDS)
else:
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./stockhelpagent.db")
    engine = create_engine(DATABASE_URL, future=True)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def init_db():
    from src.db import models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def make_demo_database_read_only() -> None:
    """Public demo: SQLite itself refuses every change from now on (PRAGMA query_only).

    The demo has exactly one database connection (see above), so setting the pragma on it covers every session,
    including any code path that bypasses the API's request checks.  It cannot be undone through the API: no
    endpoint runs PRAGMA statements.  Returns only once SQLite reports the mode as on."""
    from src.demo_data import is_public_mode
    if not is_public_mode():
        raise RuntimeError("make_demo_database_read_only() is for the read-only public demo only")
    conn = _demo_database_connection()
    conn.execute("PRAGMA query_only = ON")
    if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
        raise RuntimeError("SQLite did not enable query_only for the public demo database")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
