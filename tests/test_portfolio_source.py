"""Portfolio source: Robinhood-first with manual fallback, and a reader that never logs in."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src import portfolio_source as ps
from src.robinhood_reader import RobinhoodReader

PRICES = {"AAA": 10.0, "BBB": 2.0}


def price(symbol):
    return PRICES.get(symbol)


def test_manual_round_trip_and_equity(tmp_path):
    path = tmp_path / "p.json"
    ps.save_manual(50, [{"symbol": " aaa ", "quantity": 3}, {"symbol": "bbb", "quantity": 5, "price": 4}], path)
    result = ps.manual_portfolio(price, path)
    assert result["source"] == "manual"
    assert result["holdings"]["AAA"]["equity"] == "30.00"   # price looked up
    assert result["holdings"]["BBB"]["equity"] == "20.00"   # explicit price wins
    assert float(result["equity"]) == 100.0
    assert result["buying_power"] == "50.00"


def test_zero_quantity_rows_are_dropped(tmp_path):
    path = tmp_path / "p.json"
    ps.save_manual(1, [{"symbol": "AAA", "quantity": 0}, {"symbol": "", "quantity": 4}], path)
    assert ps.load_manual(path)["holdings"] == []


def test_robinhood_preferred_when_logged_in(tmp_path):
    reader = SimpleNamespace(logged_in=True, get_portfolio=lambda: {"cash": "9", "holdings": {}})
    ps.save_manual(1, [], tmp_path / "p.json")
    assert ps.get_portfolio(reader, price, tmp_path / "p.json")["source"] == "robinhood"


def test_falls_back_to_manual_when_session_expired(tmp_path):
    ps.save_manual(7, [], tmp_path / "p.json")
    result = ps.get_portfolio(SimpleNamespace(logged_in=False), price, tmp_path / "p.json")
    assert result["source"] == "manual" and result["cash"] == "7.00"


def test_falls_back_when_robinhood_read_raises(tmp_path):
    def boom():
        raise RuntimeError("api changed")
    ps.save_manual(7, [], tmp_path / "p.json")
    reader = SimpleNamespace(logged_in=True, get_portfolio=boom)
    assert ps.get_portfolio(reader, price, tmp_path / "p.json")["source"] == "manual"


def test_unavailable_when_nothing_configured(tmp_path):
    with pytest.raises(ps.PortfolioUnavailable):
        ps.get_portfolio(SimpleNamespace(logged_in=False), price, tmp_path / "missing.json")


def test_status_reports_active_source(tmp_path):
    assert ps.status(SimpleNamespace(logged_in=False), tmp_path / "x.json")["active_source"] is None
    ps.save_manual(1, [], tmp_path / "x.json")
    assert ps.status(SimpleNamespace(logged_in=False), tmp_path / "x.json")["active_source"] == "manual"


def test_reader_never_starts_a_login(tmp_path):
    with patch("src.robinhood_reader.r.login", side_effect=AssertionError("login called")):
        reader = RobinhoodReader(username="u", password="p", session_path=str(tmp_path / "none.pickle"))
    assert reader.logged_in is False


def test_total_equity_is_included_even_when_robinhood_reports_none(tmp_path):
    reader = SimpleNamespace(logged_in=True, get_portfolio=lambda: {
        "cash": "10", "equity": None, "holdings": {"A": {"equity": "30"}}})
    assert ps.get_portfolio(reader, price, tmp_path / "x.json")["total_equity"] == 40.0
    ps.save_manual(5, [{"symbol": "AAA", "quantity": 2, "price": 10}], tmp_path / "m.json")
    assert ps.get_portfolio(SimpleNamespace(logged_in=False), price, tmp_path / "m.json")["total_equity"] == 25.0
