"""
Demo data provider.

When DEMO_MODE is enabled (env var DEMO_MODE=true), the app runs fully offline on
deterministic, synthetic data: no real credentials, no live market data, no real
company/portfolio information. This module is the single source of that fake data
and the single place that patches third-party network clients (yfinance) so every
caller elsewhere in the codebase keeps working unmodified.

This exists so the project can be shared publicly (e.g. with recruiters) without
exposing a real brokerage account, API keys, or live financial data.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def is_demo_mode() -> bool:
    return os.getenv("DEMO_MODE", "false").strip().lower() in ("1", "true", "yes", "on")


def cache_root() -> Path:
    """Where cached signals/universe/models/portfolio live.

    Demo mode uses an isolated ``.cache_demo`` folder (instead of ``.cache``) so it never
    reads or writes a real, non-demo instance's cached data when both share a checkout.
    """
    base = Path(__file__).resolve().parent.parent
    return base / (".cache_demo" if is_demo_mode() else ".cache")


# A handful of familiar-shaped tickers with fictional company names (never the real
# issuer) so the dashboard looks populated; anything else is generated from its symbol.
_PROFILES: Dict[str, Dict[str, Any]] = {
    "NVDA": {"name": "Nova Silicon Corp", "sector": "Technology", "industry": "Semiconductors", "base_price": 140.0},
    "TSLA": {"name": "Tesloid Motors Inc", "sector": "Consumer Cyclical", "industry": "Auto Manufacturers", "base_price": 250.0},
    "MSFT": {"name": "Microsphere Corp", "sector": "Technology", "industry": "Software - Infrastructure", "base_price": 410.0},
    "AAPL": {"name": "Appleseed Devices Inc", "sector": "Technology", "industry": "Consumer Electronics", "base_price": 190.0},
    "GOOGL": {"name": "Globesearch Inc", "sector": "Communication Services", "industry": "Internet Content", "base_price": 165.0},
    "AMZN": {"name": "Amazonia Commerce Inc", "sector": "Consumer Cyclical", "industry": "Internet Retail", "base_price": 180.0},
    "META": {"name": "Metaversal Inc", "sector": "Communication Services", "industry": "Internet Content", "base_price": 480.0},
    "INTC": {"name": "Integron Semiconductor Corp", "sector": "Technology", "industry": "Semiconductors", "base_price": 30.0},
    "IBM": {"name": "Ironbridge Machines Inc", "sector": "Technology", "industry": "IT Services", "base_price": 190.0},
    "AMD": {"name": "Ambercore Devices Inc", "sector": "Technology", "industry": "Semiconductors", "base_price": 150.0},
}

_SECTORS = ["Technology", "Healthcare", "Industrials", "Consumer Cyclical", "Financial Services", "Energy", "Utilities"]


def _seed_for(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(digest, 16) % (2 ** 32)


def _profile(symbol: str) -> Dict[str, Any]:
    symbol = symbol.upper()
    if symbol in _PROFILES:
        return _PROFILES[symbol]
    rnd = random.Random(_seed_for("profile", symbol))
    return {
        "name": f"{symbol.title()} Holdings Inc",
        "sector": rnd.choice(_SECTORS),
        "industry": "Diversified",
        "base_price": round(rnd.uniform(15, 300), 2),
    }


def company_name(symbol: str) -> str:
    return _profile(symbol)["name"]


def price_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Deterministic, synthetic daily OHLCV history in the same shape as yfinance's."""
    days = {"5d": 5, "1mo": 22, "3mo": 65, "6mo": 130, "1y": 252, "2y": 504, "5y": 1260}.get(period, 252)
    rnd = random.Random(_seed_for("history", symbol, period))
    price = _profile(symbol)["base_price"] * rnd.uniform(0.6, 1.0)
    drift = rnd.uniform(-0.0003, 0.0007)
    vol = rnd.uniform(0.012, 0.028)
    dates = pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=days)
    rows = []
    for d in dates:
        price = max(0.5, price * (1 + rnd.gauss(drift, vol)))
        open_ = price * (1 + rnd.gauss(0, 0.003))
        high = max(open_, price) * (1 + abs(rnd.gauss(0, 0.004)))
        low = min(open_, price) * (1 - abs(rnd.gauss(0, 0.004)))
        volume = int(max(1e5, rnd.gauss(3_000_000, 800_000)))
        rows.append((d, round(open_, 2), round(high, 2), round(low, 2), round(price, 2), volume))
    return pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).set_index("Date")


def ticker_info(symbol: str) -> Dict[str, Any]:
    p = _profile(symbol)
    hist = price_history(symbol, "1y")
    close = hist["Close"]
    rnd = random.Random(_seed_for("info", symbol))
    return {
        "longName": p["name"],
        "shortName": p["name"],
        "website": f"https://www.example-{symbol.lower()}.test",
        "sector": p["sector"],
        "industry": p["industry"],
        "marketCap": int(float(close.iloc[-1]) * rnd.randint(50_000_000, 900_000_000)),
        "trailingPE": round(rnd.uniform(8, 45), 1),
        "forwardPE": round(rnd.uniform(8, 40), 1),
        "pegRatio": round(rnd.uniform(0.5, 3.0), 2),
        "priceToBook": round(rnd.uniform(1, 15), 2),
        "debtToEquity": round(rnd.uniform(5, 150), 1),
        "returnOnEquity": round(rnd.uniform(-0.1, 0.45), 3),
        "revenueGrowth": round(rnd.uniform(-0.1, 0.4), 3),
        "earningsGrowth": round(rnd.uniform(-0.2, 0.5), 3),
        "profitMargins": round(rnd.uniform(-0.05, 0.35), 3),
        "currentPrice": round(float(close.iloc[-1]), 2),
        "fiftyTwoWeekLow": round(float(close.min()), 2),
        "fiftyTwoWeekHigh": round(float(close.max()), 2),
    }


def sec_financial_summary(symbol: str) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("sec", symbol))
    today = datetime.now(timezone.utc).date()
    forms = rnd.sample(["10-K", "10-Q", "8-K", "DEF 14A"], k=3)
    dates = [(today - timedelta(days=30 * i)).isoformat() for i in range(len(forms))]
    return {
        "symbol": symbol.upper(),
        "cik": str(_seed_for("cik", symbol))[:10].zfill(10),
        "company_name": company_name(symbol),
        "recent_filings": {"form": forms, "filingDate": dates},
        "source": "demo_fixture",
    }


def news_headlines(symbol: str, name: Optional[str] = None) -> List[Dict[str, Any]]:
    name = name or company_name(symbol)
    rnd = random.Random(_seed_for("news", symbol))
    templates = [
        "{name} beats quarterly expectations as demand stays strong",
        "Analysts raise price target on {name} citing margin expansion",
        "{name} unveils new product roadmap at investor day",
        "{name} shares steady after broad market pullback",
        "What's next for {name} after its latest earnings call",
        "{name} expands into new markets, executives say",
    ]
    now = datetime.now(timezone.utc)
    count = rnd.randint(3, len(templates))
    picks = rnd.sample(templates, k=count)
    return [
        {
            "title": t.format(name=name),
            "link": f"https://example-news.test/{symbol.lower()}/{i}",
            "published_at": (now - timedelta(hours=rnd.randint(1, 96))).isoformat(),
            "source": "Demo Wire",
        }
        for i, t in enumerate(picks)
    ]


def github_activity(company: str) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("github", company))
    return {
        "repositories_scanned": rnd.randint(5, 60),
        "organizations": [f"{company.lower()}-oss"],
        "stars_on_linux_repos": rnd.randint(0, 5000),
        "recent_commits": rnd.randint(0, 3000),
        "cloud_native_repos": rnd.randint(0, 20),
        "cloud_native_fraction": round(rnd.uniform(0, 1), 2),
        "top_languages": {"Python": rnd.randint(10, 90), "Go": rnd.randint(0, 50), "C++": rnd.randint(0, 40)},
        "status": "ok",
        "source": "demo_fixture",
    }


def kernel_contribution_stats() -> Dict[str, Any]:
    rnd = random.Random(_seed_for("kernel"))
    return {
        "commits_last_12m": rnd.randint(0, 800),
        "recent_commit_share_pct": round(rnd.uniform(0, 5), 2),
        "sample_size": rnd.randint(100, 5000),
        "maintained_subsystems": [],
        "maintainer_entries_total": rnd.randint(0, 20),
        "status": "ok",
        "source": "demo_fixture",
    }


def stackoverflow_usage_trend(company: Optional[str] = None) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("so-trend", company or ""))
    return {
        "linux_tagged_questions": rnd.randint(0, 10000),
        "company_mentions": rnd.randint(0, 500),
        "status": "ok",
        "source": "demo_fixture",
    }


def stackoverflow_sentiment(company: Optional[str] = None) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("so-sentiment", company or ""))
    return {
        "recent_questions": rnd.randint(0, 200),
        "answered_share": round(rnd.uniform(0.3, 0.95), 2),
        "adoption_trend": rnd.choice(["active", "inactive"]),
        "status": "ok",
        "source": "demo_fixture",
    }


def innovation_summary(symbol: str) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("innovation", symbol))
    rd = {
        "fiscal_year_end": f"{datetime.now(timezone.utc).year - 1}-12-31",
        "rd_expense": rnd.randint(50_000_000, 20_000_000_000),
        "rd_growth_pct": round(rnd.uniform(-5, 30), 1),
        "rd_intensity_pct": round(rnd.uniform(2, 22), 2),
        "rd_cagr_3y_pct": round(rnd.uniform(-2, 25), 1),
    }
    research = {"papers_last_year": rnd.randint(0, 400), "trend_pct": round(rnd.uniform(-20, 40), 1)}
    return {
        "status": "ok",
        "score": round(rnd.uniform(0.2, 0.95), 4),
        "rd": rd,
        "research": research,
        "sources": ["sec_edgar", "openalex"],
        "reasons": [f"R&D is {rd['rd_intensity_pct']:.1f}% of revenue", f"R&D spending {rd['rd_growth_pct']:+.0f}% year over year"],
    }


def demo_portfolio() -> Dict[str, Any]:
    """A plausible small portfolio used to seed the manual-portfolio fallback."""
    holdings = [
        {"symbol": "NVDA", "quantity": 4, "average_buy_price": 118.5},
        {"symbol": "MSFT", "quantity": 3, "average_buy_price": 375.0},
        {"symbol": "AMD", "quantity": 6, "average_buy_price": 132.0},
    ]
    return {"cash": 850.0, "holdings": holdings}


# --------------------------------------------------------------------------- yfinance shim

class _FastInfo(dict):
    """Minimal stand-in for yfinance's fast_info (supports both dict and attribute access)."""

    def __getattr__(self, item: str) -> Any:
        mapping = {"last_price": "lastPrice"}
        try:
            return self[mapping.get(item, item)]
        except KeyError as exc:
            raise AttributeError(item) from exc


class _FakeTicker:
    def __init__(self, symbol: str):
        self.symbol = symbol.upper()

    @property
    def info(self) -> Dict[str, Any]:
        return ticker_info(self.symbol)

    @property
    def fast_info(self) -> _FastInfo:
        return _FastInfo({"lastPrice": ticker_info(self.symbol)["currentPrice"]})

    @property
    def calendar(self) -> Dict[str, Any]:
        rnd = random.Random(_seed_for("calendar", self.symbol))
        next_earnings = datetime.now(timezone.utc) + timedelta(days=rnd.randint(5, 80))
        return {"Earnings Date": [next_earnings]}

    def history(self, period: str = "1y", **_kwargs: Any) -> pd.DataFrame:
        return price_history(self.symbol, period)


def _fake_download(symbols: Any, period: str = "1y", **_kwargs: Any) -> pd.DataFrame:
    if isinstance(symbols, str):
        symbols = symbols.split()
    frames = {sym: price_history(sym, period) for sym in symbols}
    return pd.concat(frames, axis=1)


def install_if_demo_mode() -> bool:
    """Patch `yfinance` with a fully synthetic module when DEMO_MODE is on.

    Every caller in this codebase does `import yfinance as yf` lazily inside a
    function, so replacing the module in sys.modules once, before those functions
    run, is enough to make the whole app work offline with no real market data.
    """
    if not is_demo_mode():
        return False
    if getattr(sys.modules.get("yfinance"), "__demo_fixture__", False):
        return True  # already patched

    fake = types.ModuleType("yfinance")
    fake.Ticker = _FakeTicker  # type: ignore[attr-defined]
    fake.download = _fake_download  # type: ignore[attr-defined]
    fake.__demo_fixture__ = True  # type: ignore[attr-defined]
    sys.modules["yfinance"] = fake
    return True
