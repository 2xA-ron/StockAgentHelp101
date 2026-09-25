"""
PeakEquityTracker

Persists the running peak of portfolio equity so drawdown can be measured
against a real high-water mark instead of the current value.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.db.models import PeakEquity

_ROW_ID = 1


class PeakEquityTracker:
    def __init__(self, session: Session):
        self.session = session

    def peak(self) -> float:
        row = self.session.get(PeakEquity, _ROW_ID)
        return float(row.equity) if row else 0.0

    def update(self, equity: float) -> float:
        """Record `equity`, raise the stored peak if it is a new high, return the peak."""
        row = self.session.get(PeakEquity, _ROW_ID)
        if row is None:
            row = PeakEquity(id=_ROW_ID, equity=max(equity, 0.0), updated_at=datetime.now(timezone.utc))
            self.session.add(row)
        elif equity > row.equity:
            row.equity = equity
            row.updated_at = datetime.now(timezone.utc)
        self.session.commit()
        return float(row.equity)
