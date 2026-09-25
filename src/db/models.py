"""
Database models for persisting analyses, trades, alerts, and portfolio snapshots.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, JSON, Text
from src.db.database import Base


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), index=True, nullable=False)
    company_name = Column(String(255))
    score = Column(Float)
    recommendation = Column(String(10))
    financial_data = Column(JSON)
    linux_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class TradeRecord(Base):
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), index=True, nullable=False)
    side = Column(String(4), nullable=False)
    quantity = Column(Float, nullable=False)
    price = Column(Float)
    total = Column(Float)
    status = Column(String(20))
    raw_response = Column(JSON)
    executed_at = Column(DateTime, default=datetime.utcnow)


class AlertRecord(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    level = Column(String(20))
    message = Column(Text)
    meta = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class PortfolioSnapshot(Base):
    __tablename__ = "portfolio_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    equity = Column(Float)
    cash = Column(Float)
    buying_power = Column(Float)
    holdings = Column(JSON)
    captured_at = Column(DateTime, default=datetime.utcnow)


class DecisionRecord(Base):
    """A decision you logged (buy/hold/skip/trim) -- not an order. Lets the app show you, later, what
    actually happened after you decided, instead of only ever showing today's snapshot."""
    __tablename__ = "decisions"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), index=True, nullable=False)
    action = Column(String(10), nullable=False)     # BUY / HOLD / SKIP / TRIM
    amount_usd = Column(Float)
    note = Column(Text)
    score = Column(Float)                            # investment score at the time, if known
    price = Column(Float)                             # price at the time, if known
    created_at = Column(DateTime, default=datetime.utcnow)


class WatchlistItem(Base):
    """Symbols you asked the app to keep an eye on, beyond the built-in watchlist/shortlist."""
    __tablename__ = "watchlist_items"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), unique=True, index=True, nullable=False)
    note = Column(Text)
    added_at = Column(DateTime, default=datetime.utcnow)


class AlertRule(Base):
    """A price/volume trip-wire you set yourself, on top of the built-in cheap+heating-up monitor.
    Fires once, then deactivates, so it doesn't nag."""
    __tablename__ = "alert_rules"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), index=True, nullable=False)
    kind = Column(String(20), nullable=False)         # price_below / price_above / volume_x
    threshold = Column(Float, nullable=False)
    active = Column(Integer, default=1)                # 1/0: SQLite has no native bool via create_all default
    created_at = Column(DateTime, default=datetime.utcnow)
    triggered_at = Column(DateTime)


class AlertSnooze(Base):
    """Silences the built-in monitor for one symbol until a given time."""
    __tablename__ = "alert_snoozes"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), unique=True, index=True, nullable=False)
    until = Column(DateTime, nullable=False)


class PeakEquity(Base):
    """Single-row table holding the highest portfolio equity ever observed."""
    __tablename__ = "peak_equity"

    id = Column(Integer, primary_key=True)
    equity = Column(Float, nullable=False, default=0.0)
    updated_at = Column(DateTime, default=datetime.utcnow)
