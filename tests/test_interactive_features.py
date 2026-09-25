"""Decision log, watchlist, snooze and custom alert rules."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.database import Base
from src.db.models import AlertRecord, AlertRule, AlertSnooze, WatchlistItem
from src.decision_log import ACTIONS, summarize, with_outcome
from src.monitor import check_alert_rules, snoozed_symbols, user_watchlist_symbols

NOW = datetime(2026, 9, 23, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def db():
    from src.db import models  # noqa: F401
    engine = create_engine("sqlite://", future=True)
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, future=True)() as s:
        yield s


def test_user_watchlist_symbols(db):
    db.add_all([WatchlistItem(symbol="ONDS"), WatchlistItem(symbol="TYGO")])
    db.commit()
    assert set(user_watchlist_symbols(db)) == {"ONDS", "TYGO"}


def test_snoozed_symbols_only_future(db):
    db.add_all([
        AlertSnooze(symbol="ONDS", until=(NOW + timedelta(days=3)).replace(tzinfo=None)),
        AlertSnooze(symbol="TYGO", until=(NOW - timedelta(days=1)).replace(tzinfo=None)),  # expired
    ])
    db.commit()
    assert snoozed_symbols(db, NOW) == {"ONDS"}


def flat_history(price=10.0, volume=1_000_000, n=30):
    idx = pd.date_range("2026-08-01", periods=n)
    return pd.DataFrame({"Close": [price] * n, "Volume": [volume] * n}, index=idx)


class _FakeOpportunity:
    def __init__(self, hist):
        self._hist = hist

    def get_history(self, symbol, period):
        return self._hist


def test_price_below_rule_fires_once(db, monkeypatch):
    hist = flat_history(price=8.0)
    monkeypatch.setattr("src.analysis.opportunity.OpportunityAnalyzer", lambda: _FakeOpportunity(hist))

    db.add(AlertRule(symbol="ONDS", kind="price_below", threshold=9.0, active=1))
    db.commit()

    raised = check_alert_rules(db, now=NOW)
    assert len(raised) == 1 and raised[0]["signal"] == "RULE"
    rule = db.query(AlertRule).one()
    assert rule.active == 0                       # fires once, then deactivates
    assert db.query(AlertRecord).count() == 1

    raised_again = check_alert_rules(db, now=NOW)  # inactive rule: silent on the next scan
    assert raised_again == []


def test_price_below_rule_not_yet_hit(db, monkeypatch):
    hist = flat_history(price=12.0)
    monkeypatch.setattr("src.analysis.opportunity.OpportunityAnalyzer", lambda: _FakeOpportunity(hist))
    db.add(AlertRule(symbol="ONDS", kind="price_below", threshold=9.0, active=1))
    db.commit()
    assert check_alert_rules(db, now=NOW) == []
    assert db.query(AlertRule).one().active == 1


def test_volume_x_rule(db, monkeypatch):
    idx = pd.date_range("2026-08-01", periods=25)
    volumes = [1_000_000] * 24 + [5_000_000]
    hist = pd.DataFrame({"Close": [10.0] * 25, "Volume": volumes}, index=idx)
    monkeypatch.setattr("src.analysis.opportunity.OpportunityAnalyzer", lambda: _FakeOpportunity(hist))
    db.add(AlertRule(symbol="TYGO", kind="volume_x", threshold=3.0, active=1))
    db.commit()
    raised = check_alert_rules(db, now=NOW)
    assert len(raised) == 1 and "volume" in raised[0]["reasons"][0]


def test_decision_log_summary_excludes_same_day_and_unknown():
    now = datetime.now(timezone.utc)                   # summarize() measures age against the real clock
    rows = [
        {"created_at": now.isoformat(), "return_since_pct": 5.0},        # too fresh (<1 day old)
        {"created_at": (now - timedelta(days=3)).isoformat(), "return_since_pct": 5.0},
        {"created_at": (now - timedelta(days=3)).isoformat(), "return_since_pct": -2.0},
        {"created_at": (now - timedelta(days=3)).isoformat(), "return_since_pct": None},  # price unknown
    ]
    out = summarize(rows)
    assert out["n"] == 2 and out["positive"] == 1
    assert out["avg_return_pct"] == pytest.approx(1.5)


def test_decision_log_summary_empty_is_not_zero():
    assert summarize([])["n"] == 0
    assert "avg_return_pct" not in summarize([])


def test_with_outcome_needs_both_prices(monkeypatch):
    monkeypatch.setattr("src.decision_log.current_price", lambda s: 11.0)
    out = with_outcome({"symbol": "ONDS", "price": 10.0})
    assert out["return_since_pct"] == 10.0

    out_missing = with_outcome({"symbol": "ONDS", "price": None})
    assert out_missing["return_since_pct"] is None


def test_actions_are_the_ones_the_api_accepts():
    assert ACTIONS == ("BUY", "HOLD", "SKIP", "TRIM")
