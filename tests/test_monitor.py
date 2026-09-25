"""Monitor: cheap + heating-up news raises one alert; unknown data never does."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.database import Base
from src.db.models import AlertRecord
from src.monitor import DEFAULTS, Signal, evaluate, scan_once

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)


def opp(off_high=-25.0, score=60.0, status="ok"):
    return {"status": status, "valuation": {"off_52w_high_pct": off_high},
            "opportunity_score": score, "latest_price": 10.0}


def news(buzz=80.0, recent=0.2, status="ok"):
    return {"status": status, "buzz_score": buzz, "recent_sentiment": recent,
            "headlines": [{"title": "Big contract win"}]}


@pytest.fixture
def db():
    from src.db import models  # noqa: F401
    engine = create_engine("sqlite://", future=True)
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, future=True)() as s:
        yield s


@pytest.mark.parametrize("o,n,level", [
    (opp(), news(), "STRONG"),
    (opp(score=40), news(), "WATCH"),                 # cheap + buzz, technicals not turning yet
    (opp(off_high=-5), news(), "NONE"),               # not cheap
    (opp(), news(buzz=40), "NONE"),                   # coverage not heating up
    (opp(), news(recent=-0.3), "NONE"),               # coverage negative
    (opp(status="unavailable"), news(), "UNKNOWN"),   # missing data is not "neutral"
    (opp(), news(status="unavailable"), "UNKNOWN"),
])
def test_evaluate(o, n, level):
    assert evaluate(o, n, DEFAULTS).level == level


def run(db, fetch, **kw):
    return scan_once(db, kw.pop("symbols", ["AAA"]), fetch=fetch, now=kw.pop("now", NOW), sleep=lambda s: None, **kw)


def test_alert_is_persisted_and_notified_once(db):
    seen = []
    raised = run(db, lambda s: (opp(), news()), notifiers=[seen.append])
    assert [a["signal"] for a in raised] == ["STRONG"] and len(seen) == 1
    row = db.query(AlertRecord).one()
    assert row.meta["symbol"] == "AAA" and "52-week high" in row.message


def test_same_signal_is_not_repeated_within_window(db):
    fetch = lambda s: (opp(), news())  # noqa: E731
    assert len(run(db, fetch)) == 1
    assert run(db, fetch, now=NOW + timedelta(hours=1)) == []
    assert len(run(db, fetch, now=NOW + timedelta(hours=25))) == 1   # window elapsed
    assert db.query(AlertRecord).count() == 2


def test_upgrade_from_watch_to_strong_alerts_again(db):
    run(db, lambda s: (opp(score=40), news()))
    raised = run(db, lambda s: (opp(score=70), news()), now=NOW + timedelta(hours=1))
    assert [a["signal"] for a in raised] == ["STRONG"]


def test_unknown_and_none_never_alert(db):
    assert run(db, lambda s: (opp(status="unavailable"), news())) == []
    assert run(db, lambda s: (opp(off_high=-1), news())) == []
    assert db.query(AlertRecord).count() == 0


def test_one_failing_symbol_does_not_stop_the_scan(db):
    def fetch(sym):
        if sym == "BAD":
            raise RuntimeError("network")
        return opp(), news()
    raised = run(db, fetch, symbols=["BAD", "GOOD"])
    assert [a["symbol"] for a in raised] == ["GOOD"]


def test_held_symbols_are_flagged_with_position_limits(db):
    portfolio = {"equity": 1000, "buying_power": 1000, "holdings": {}}
    raised = run(db, lambda s: (opp(), news()), held=["AAA"], portfolio=portfolio)
    assert raised[0]["held"] is True and "you hold this" in raised[0]["message"]
    assert raised[0]["suggestion"]["status"] == "ok"


def test_notifier_failure_does_not_lose_the_alert(db):
    def boom(alert):
        raise RuntimeError("ntfy down")
    assert len(run(db, lambda s: (opp(), news()), notifiers=[boom])) == 1
    assert db.query(AlertRecord).count() == 1


# ---- buy ideas attached to alerts
CFG_RISK = {"risk_management": {"max_position_size_percent": 20.0, "stop_loss_percent": 10.0,
                                "max_drawdown_percent": 15.0, "min_cash_reserve_percent": 10.0},
            "allocation": {"min_ticket": 5}}
EVID = {"horizon_days": 21, "cheap_pct": 15.0, "period": "5y", "stocks_with_events": 298, "verdict": "cheapness_only", "age_days": 1.0,
        "pattern": {"n": 6263, "median_pct": 1.68, "pct_positive": 55.9, "p10_pct": -13.61, "p90_pct": 17.58},
        "any_day": {"n": 17376, "median_pct": 0.55, "pct_positive": 52.2},
        "edge_vs_any_day": {"low_pct": 0.82, "high_pct": 1.53}, "edge_vs_cheap_only": {"low_pct": -0.02, "high_pct": 0.62},
        "limitations": ["Survivorship bias."]}


def test_alert_carries_a_sized_idea_even_with_almost_no_cash(db):
    pf = {"cash": "0.15", "buying_power": "0.15", "equity": None, "holdings": {"HELD": {"equity": "80"}}}
    raised = run(db, lambda s: (opp(), news()), portfolio=pf, config=CFG_RISK, evidence=EVID)
    a = raised[0]
    assert a["idea"]["amount"] > 5 and a["idea"]["funding"]["deposit_needed"] > 0
    assert "Idea: about $" in a["message"] and "if you choose to" in a["message"] and "you'd need to add about $" in a["message"]
    assert "median +1.7%" in a["message"] and "worst 1 in 10 lost 14%+" in a["message"]
    assert "comes from the stock being cheap, not from the turning signals" in a["message"]
    stored = db.query(AlertRecord).one()
    assert stored.meta["idea"]["amount"] == a["idea"]["amount"] and stored.meta["idea"]["evidence"]["verdict"] == "cheapness_only"


def test_idea_uses_the_stocks_own_history_when_available(db):
    idx = pd.date_range("2025-01-01", periods=300, freq="B")
    pf = {"cash": "500", "buying_power": "500", "equity": None, "holdings": {}}
    raised = run(db, lambda s: (opp(), news()), portfolio=pf, config=CFG_RISK, evidence=EVID,
                 history_fn=lambda s: pd.DataFrame({"Close": np.linspace(10, 12, 300)}, index=idx))
    assert raised[0]["idea"]["risk"]["stock_21d"]["observations"] > 200
    assert raised[0]["idea"]["funding"]["deposit_needed"] == 0.0


def test_a_failing_history_lookup_does_not_lose_the_alert(db):
    pf = {"cash": "0.15", "buying_power": "0.15", "equity": None, "holdings": {"HELD": {"equity": "80"}}}
    def boom(sym):
        raise RuntimeError("yfinance down")
    raised = run(db, lambda s: (opp(), news()), portfolio=pf, config=CFG_RISK, evidence=EVID, history_fn=boom)
    assert len(raised) == 1 and raised[0]["idea"]["risk"]["stock_21d"] is None


def test_without_a_portfolio_there_is_no_idea_but_the_alert_still_fires(db):
    raised = run(db, lambda s: (opp(), news()), portfolio=None, config=CFG_RISK, evidence=EVID)
    assert len(raised) == 1 and raised[0]["idea"] is None and "Idea:" not in raised[0]["message"]


def test_signal_sink_collects_what_the_scan_fetched(db):
    sink = {}
    run(db, lambda s: (opp(), news()), symbols=["AAA", "BBB"], signal_sink=sink)
    assert set(sink) == {"AAA", "BBB"} and sink["AAA"]["opportunity"]["status"] == "ok"
