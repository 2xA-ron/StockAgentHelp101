"""Wide scan: shortlist the cheapest, best-setting-up names from price data alone. No network."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src import monitor, wide_scan


def hist(prices, volume=1_000_000):
    idx = pd.date_range("2025-09-01", periods=len(prices), freq="B")
    return pd.DataFrame({"Close": prices, "Volume": volume}, index=idx)


def fell_then_bounced(n=260, peak=100.0, low=55.0, last=60.0):
    """Rally to a peak, sell off hard, then start turning up: a classic 'cheap and firming' shape."""
    up = np.linspace(60, peak, n // 2)
    down = np.linspace(peak, low, n // 3)
    base = np.linspace(low, last, n - len(up) - len(down))
    return list(np.concatenate([up, down, base]))


def near_high(n=260):
    return list(np.linspace(50, 100, n))


def short_history():
    return list(np.linspace(10, 12, 60))


HISTORIES = {
    "CHEAP1": hist(fell_then_bounced(low=55, last=60)),
    "CHEAP2": hist(fell_then_bounced(low=40, last=45)),
    "HIGH": hist(near_high()),                   # at its high: not an underdog
    "NEW": hist(short_history()),                # too little history for a 200-day average
}


def test_only_cheap_names_with_enough_history_are_ranked():
    out = wide_scan.rank_prefilter(HISTORIES, {"shortlist_size": 10})
    symbols = [r["symbol"] for r in out]
    assert set(symbols) == {"CHEAP1", "CHEAP2"}
    assert all(r["off_high_pct"] <= -15 for r in out)


def test_shortlist_is_sorted_best_first_and_capped():
    out = wide_scan.rank_prefilter(HISTORIES, {"shortlist_size": 1})
    assert len(out) == 1
    both = wide_scan.rank_prefilter(HISTORIES, {"shortlist_size": 10})
    assert [r["score"] for r in both] == sorted((r["score"] for r in both), reverse=True)


def test_min_off_high_threshold_is_respected():
    assert wide_scan.rank_prefilter(HISTORIES, {"min_off_high_pct": 90}) == []


def test_broken_or_empty_histories_do_not_crash_the_ranking():
    bad = {"NONE": None, "EMPTY": hist([]), "NAN": hist([float("nan")] * 260), **HISTORIES}
    assert {r["symbol"] for r in wide_scan.rank_prefilter(bad, {"shortlist_size": 10})} == {"CHEAP1", "CHEAP2"}


def test_run_wide_scan_persists_and_reports(tmp_path):
    path = tmp_path / "shortlist.json"
    seen = {}

    def fake_download(symbols, chunk):
        seen["symbols"], seen["chunk"] = symbols, chunk
        return HISTORIES

    result = wide_scan.run_wide_scan({"chunk_size": 50}, ["CHEAP1", "CHEAP2", "HIGH", "NEW"], fake_download, path)
    assert seen == {"symbols": ["CHEAP1", "CHEAP2", "HIGH", "NEW"], "chunk": 50}
    assert result["universe_size"] == 4 and result["with_history"] == 4 and len(result["candidates"]) == 2
    assert json.loads(path.read_text())["candidates"] == result["candidates"]
    assert wide_scan.shortlist_symbols(path) and set(wide_scan.shortlist_symbols(path)) == {"CHEAP1", "CHEAP2"}


def test_missing_or_corrupt_shortlist_reads_as_none_and_stale(tmp_path):
    path = tmp_path / "s.json"
    assert wide_scan.load_shortlist(path) is None and wide_scan.shortlist_symbols(path) == []
    assert wide_scan.is_stale({}, path) is True
    path.write_text("{not json")
    assert wide_scan.load_shortlist(path) is None
    path.write_text(json.dumps({"candidates": []}))          # no timestamp
    assert wide_scan.load_shortlist(path) is None


def test_staleness_follows_the_configured_interval(tmp_path):
    path = tmp_path / "s.json"
    def write(hours_ago):
        path.write_text(json.dumps({"generated_at": (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(),
                                    "candidates": [{"symbol": "AAA"}]}))
    write(2);  assert wide_scan.is_stale({"interval_hours": 24}, path) is False
    write(30); assert wide_scan.is_stale({"interval_hours": 24}, path) is True
    write(30); assert wide_scan.is_stale({"interval_hours": 48}, path) is False


def test_monitor_universe_merges_watchlist_shortlist_and_holdings(monkeypatch):
    from src import portfolio_source
    monkeypatch.setattr(portfolio_source, "get_portfolio",
                        lambda: {"holdings": {"HELD": {"quantity": "3"}, "SOLD": {"quantity": "0"}}, "source": "manual"})
    symbols, held, portfolio = monitor.load_universe({"watchlist": ["W1"], "wide_scan": {"enabled": True}}, shortlist=["S1", "S2"])
    assert symbols == ["W1", "S1", "S2", "HELD"]              # a fully sold position (qty 0) is not scanned
    assert held == ["HELD"] and portfolio["source"] == "manual"


def test_disabled_wide_scan_adds_no_shortlist(monkeypatch, tmp_path):
    from src import portfolio_source
    monkeypatch.setattr(portfolio_source, "get_portfolio", lambda: (_ for _ in ()).throw(portfolio_source.PortfolioUnavailable("x")))
    monkeypatch.setattr(wide_scan, "SHORTLIST_PATH", tmp_path / "none.json")
    symbols, held, portfolio = monitor.load_universe({"watchlist": ["W1"], "wide_scan": {"enabled": False}})
    assert symbols == ["W1"] and held == [] and portfolio is None


def test_refresh_only_runs_when_stale_and_survives_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(wide_scan, "is_stale", lambda cfg=None, path=None: True)
    monkeypatch.setattr(wide_scan, "run_wide_scan", lambda cfg=None, **k: calls.append("ran") or {
        "with_history": 1, "universe_size": 1, "seconds": 0, "candidates": []})
    monitor.refresh_shortlist_if_stale({"wide_scan": {"enabled": True}})
    assert calls == ["ran"]

    monkeypatch.setattr(wide_scan, "is_stale", lambda cfg=None, path=None: False)
    monitor.refresh_shortlist_if_stale({"wide_scan": {"enabled": True}})
    assert calls == ["ran"]                                  # fresh shortlist: no rescan

    monkeypatch.setattr(wide_scan, "is_stale", lambda cfg=None, path=None: True)
    monkeypatch.setattr(wide_scan, "run_wide_scan", lambda cfg=None, **k: (_ for _ in ()).throw(RuntimeError("yahoo down")))
    monitor.refresh_shortlist_if_stale({"wide_scan": {"enabled": True}})       # must not raise
    monkeypatch.setattr(wide_scan, "is_stale", lambda cfg=None, path=None: (_ for _ in ()).throw(AssertionError("disabled -> no check")))
    monitor.refresh_shortlist_if_stale({"wide_scan": {"enabled": False}})


class StubAnalyzer:
    """Returns fixed signals so the tie-break can be tested without engineering price series."""
    def __init__(self, table):
        self.table = table

    def compute_signals(self, hist, financial=None):
        score, off_high, tech = self.table[hist.attrs["sym"]]
        return {"status": "ok", "opportunity_score": score, "latest_price": 10.0, "reasons": ["r"],
                "valuation": {"off_52w_high_pct": off_high}, "technical": tech}


def stub_histories(*syms):
    out = {}
    for s in syms:
        h = hist(list(np.linspace(10, 12, 260))); h.attrs["sym"] = s
        out[s] = h
    return out


def test_ties_break_towards_stocks_that_have_stopped_falling_not_the_deepest_drawdown():
    table = {
        "DEEP_FALLING": (46, -63.0, {"macd_hist": -0.5, "above_50d_ma": False, "volume_ratio": 0.6}),
        "TURNING":      (46, -30.0, {"macd_hist": 0.2, "macd_bullish_cross": True, "above_50d_ma": True, "volume_ratio": 1.5}),
        "HALF":         (46, -40.0, {"macd_hist": 0.1, "above_50d_ma": False, "volume_ratio": 0.9}),
        "HIGHER_SCORE": (52, -20.0, {"macd_hist": -0.1, "above_50d_ma": False, "volume_ratio": 0.5}),
    }
    out = wide_scan.rank_prefilter(stub_histories(*table), {"shortlist_size": 10}, StubAnalyzer(table))
    assert [r["symbol"] for r in out] == ["HIGHER_SCORE", "TURNING", "HALF", "DEEP_FALLING"]   # score first, then turning signs
    turning = next(r for r in out if r["symbol"] == "TURNING")
    assert turning["turning"] == ["MACD bullish cross", "MACD momentum positive", "back above 50-day average", "rising volume"]


def test_turning_signals_are_empty_for_a_stock_still_falling():
    assert wide_scan.turning_signals({"macd_hist": -1, "above_50d_ma": False, "volume_ratio": 0.5}) == []
    assert wide_scan.turning_signals({}) == []
