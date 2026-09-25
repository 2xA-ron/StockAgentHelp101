"""Drawdown guard: real peak vs. current, and the persisted peak tracker."""

from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.analysis.peak_tracker import PeakEquityTracker
from src.analysis.risk_manager import RiskManager
from src.db.database import Base
from src.execution.advisor import TradeAdvisor

CONFIG = {"risk_management": {"max_drawdown_percent": 15.0}}


@pytest.fixture
def session():
    from src.db import models  # noqa: F401
    engine = create_engine("sqlite://", future=True)
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, future=True)() as s:
        yield s


def test_halts_when_drawdown_reaches_limit():
    report = RiskManager(CONFIG).portfolio_risk_report(84_000, 100_000)
    assert report["drawdown_pct"] == 16.0
    assert report["halt_trading"] is True


def test_no_halt_below_limit():
    report = RiskManager(CONFIG).portfolio_risk_report(90_000, 100_000)
    assert report["halt_trading"] is False


def test_zero_peak_does_not_divide_by_zero():
    report = RiskManager(CONFIG).portfolio_risk_report(0, 0)
    assert report["drawdown_pct"] == 0.0
    assert report["halt_trading"] is False


def test_value_above_peak_is_not_negative_drawdown():
    assert RiskManager(CONFIG).portfolio_risk_report(110_000, 100_000)["drawdown_pct"] == 0.0


def test_tracker_only_raises_the_peak(session):
    tracker = PeakEquityTracker(session)
    assert tracker.peak() == 0.0
    assert tracker.update(100_000) == 100_000
    assert tracker.update(84_000) == 100_000   # a drop never lowers the peak
    assert tracker.update(120_000) == 120_000
    assert PeakEquityTracker(session).peak() == 120_000  # persisted, not in-memory


def test_advisor_halts_after_real_drawdown(session):
    with patch("src.execution.advisor.RobinhoodReader"):
        advisor = TradeAdvisor(CONFIG, peak_tracker=PeakEquityTracker(session))
    analysis = {"score": 0.9, "recommendation": "BUY"}
    advisor.evaluate_trade("XYZ", analysis, {"equity": 100_000, "holdings": {}})
    decision = advisor.evaluate_trade("XYZ", analysis, {"equity": 84_000, "holdings": {}})
    assert decision == {"action": "HOLD", "reason": "max drawdown exceeded"}


def test_portfolio_equity_falls_back_to_cash_plus_holdings():
    portfolio = {"equity": None, "cash": "51.62", "holdings": {"A": {"equity": "38.85"}}}
    assert TradeAdvisor.portfolio_equity(portfolio) == pytest.approx(90.47)


def test_config_drawdown_value_is_used():
    rm = RiskManager({"risk_management": {"max_drawdown_percent": 20.0}})
    assert rm.max_drawdown_pct == 20.0
    assert rm.portfolio_risk_report(84_000, 100_000)["halt_trading"] is False  # 16% < 20%
    assert rm.portfolio_risk_report(79_000, 100_000)["halt_trading"] is True


def test_repo_config_yaml_is_honoured():
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    rm = RiskManager(cfg)
    assert rm.max_drawdown_pct == cfg["risk_management"]["max_drawdown_percent"]


def test_unknown_risk_key_fails_loudly():
    with pytest.raises(ValueError, match="max_drawdown_pct"):
        RiskManager({"risk_management": {"max_drawdown_pct": 20.0}})
