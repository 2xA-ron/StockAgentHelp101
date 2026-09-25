"""Every risk setting in config.yaml is exercised by a test here (or in test_drawdown)."""

from unittest.mock import patch

import pytest

from src.analysis.portfolio_advisor import PortfolioAdvisor
from src.analysis.risk_manager import RiskManager
from src.execution.advisor import TradeAdvisor

CONFIG = {"risk_management": {
    "max_position_size_percent": 5.0,
    "stop_loss_percent": 10.0,
    "max_drawdown_percent": 15.0,
    "min_cash_reserve_percent": 10.0,
}}


def test_position_size_never_exceeds_cap_even_with_score_above_one():
    rm = RiskManager(CONFIG)
    assert rm.position_size(100_000, 7.5) == 5_000   # capped at 5%
    assert rm.position_size(100_000, -1) == 0


def test_spendable_cash_keeps_reserve():
    rm = RiskManager(CONFIG)
    assert rm.spendable_cash(cash=15_000, portfolio_value=100_000) == 5_000  # 10% reserve = 10k
    assert rm.spendable_cash(cash=5_000, portfolio_value=100_000) == 0


def test_stop_loss_price_uses_config():
    assert RiskManager({"risk_management": {"stop_loss_percent": 20.0}}).stop_loss_price(100) == 80


def test_portfolio_advisor_never_dips_into_cash_reserve():
    portfolio = {"equity": 10_000, "buying_power": 1_000, "holdings": {}}
    result = PortfolioAdvisor(CONFIG).suggest("XYZ", {"opportunity_score": 100, "latest_price": 10}, portfolio)
    assert result["buying_power_after"] == 1_000   # untouched: reserve is 10% of 10_000 equity
    assert result["suggested_dollars"] == 0
    assert any("reserve" in n for n in result["notes"])


def test_portfolio_advisor_respects_max_position():
    portfolio = {"equity": 100_000, "buying_power": 100_000, "holdings": {}}
    result = PortfolioAdvisor(CONFIG).suggest("XYZ", {"opportunity_score": 100, "latest_price": 10}, portfolio)
    assert result["suggested_dollars"] == 5_000
    assert result["pct_of_portfolio"] == 5.0


def test_trade_advisor_buy_respects_cash_reserve():
    with patch("src.execution.advisor.RobinhoodReader") as reader:
        reader.return_value.get_quote.return_value = [{"last_trade_price": "10"}]
        advisor = TradeAdvisor(CONFIG)
    analysis = {"score": 1.0, "recommendation": "BUY", "financial_data": {"volatility_annual_pct": 20}}
    portfolio = {"equity": 100_000, "buying_power": 10_500, "holdings": {}}
    decision = advisor.evaluate_trade("XYZ", analysis, portfolio)
    assert decision["action"] == "BUY"
    assert decision["estimated_cost"] <= 500   # 10_500 cash - 10_000 reserve
