"""
database.py

SQLAlchemy setup for PostgreSQL.  Override DATABASE_URL in .env.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from src.demo_data import cache_root, is_demo_mode

# Default to SQLite so the app runs stand-alone without PostgreSQL/Redis.
# Override DATABASE_URL in .env to use PostgreSQL.
# Demo mode gets its own SQLite file (under .cache_demo/) so it never shares data with a
# real, non-demo instance's database when both share a checkout.
_DEFAULT_SQLITE = f"sqlite:///{cache_root() / 'stockhelpagent_demo.db'}" if is_demo_mode() else "sqlite:///./stockhelpagent.db"
DATABASE_URL = os.getenv("DATABASE_URL", _DEFAULT_SQLITE)
if is_demo_mode() and not os.getenv("DATABASE_URL"):
    cache_root().mkdir(parents=True, exist_ok=True)

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def init_db():
    from src.db import models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
