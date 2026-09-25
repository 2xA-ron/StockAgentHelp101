"""
FastAPI dependencies.
"""

import os
import secrets
from typing import Generator

from fastapi import Header, HTTPException, status

from src.db.database import SessionLocal


def get_db() -> Generator:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_api_key(x_api_key: str = Header(default="")) -> None:
    """Reject requests that don't present the shared API_KEY from .env.

    This is a single-user, shared-secret gate suitable for a localhost tool
    -- not a substitute for real auth if this API is ever exposed beyond
    your own machine.
    """
    expected = os.getenv("API_KEY", "")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API_KEY is not configured on the server; refusing to serve requests.",
        )
    if not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key header")
