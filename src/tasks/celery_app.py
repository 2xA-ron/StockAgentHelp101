"""
Celery app configuration.  Redis is used as broker and result backend.
"""

import os
from celery import Celery  # type: ignore

from src.demo_data import is_demo_mode

if is_demo_mode():
    # Background workers (and the Redis broker they need) are not part of the offline demo.
    raise RuntimeError("Celery workers are disabled in demo mode: the demo runs no background jobs.")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "stock_help_agent",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["src.tasks.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    beat_schedule={
        "daily-screening": {
            "task": "src.tasks.tasks.run_screening_task",
            "schedule": 86400.0,  # daily
            "args": (),
        },
    },
)
