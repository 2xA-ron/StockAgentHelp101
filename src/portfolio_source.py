"""
Portfolio source: Robinhood (read-only, cached session) with a manual fallback.

Both sources return the same shape as RobinhoodReader.get_portfolio() plus a
"source" key, so PortfolioAdvisor and the dashboard don't care where it came from.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.demo_data import atomic_write_text, cache_file_exists, cache_root, read_cache_text

DEFAULT_MANUAL_PATH = cache_root() / "manual_portfolio.json"


class PortfolioUnavailable(Exception):
    """Neither a valid Robinhood session nor a saved manual portfolio exists."""


def total_equity(portfolio: Dict[str, Any]) -> float:
    """Whole-portfolio value.  Robinhood's profile often omits equity, so fall back to cash + holdings."""
    equity = portfolio.get("equity")
    if equity not in (None, ""):
        return float(equity)
    total = float(portfolio.get("cash") or 0)
    for holding in (portfolio.get("holdings") or {}).values():
        total += float(holding.get("equity") or 0)
    return total


def manual_path() -> Path:
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        return cache_root() / "manual_portfolio.json"     # never a real portfolio file
    return Path(os.getenv("MANUAL_PORTFOLIO_FILE", str(DEFAULT_MANUAL_PATH)))


def save_manual(cash: float, holdings: List[Dict[str, Any]], path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or manual_path()
    cleaned = [
        {
            "symbol": h["symbol"].strip().upper(),
            "quantity": float(h["quantity"]),
            "price": float(h["price"]) if h.get("price") not in (None, "") else None,
            "average_buy_price": float(h["average_buy_price"]) if h.get("average_buy_price") not in (None, "") else None,
        }
        for h in holdings
        if h.get("symbol") and float(h.get("quantity") or 0) > 0
    ]
    data = {"cash": float(cash), "holdings": cleaned, "updated_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_text(path, json.dumps(data, indent=2))
    return data


def load_manual(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = path or manual_path()
    if not cache_file_exists(path):
        return None
    return json.loads(read_cache_text(path))


def _latest_price(symbol: str) -> Optional[float]:
    import yfinance as yf  # type: ignore
    hist = yf.Ticker(symbol).history(period="5d")
    return float(hist["Close"].iloc[-1]) if not hist.empty else None


def manual_portfolio(price_fn: Callable[[str], Optional[float]] = _latest_price,
                     path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    saved = load_manual(path)
    if saved is None:
        return None
    holdings: Dict[str, Any] = {}
    invested = 0.0
    for h in saved["holdings"]:
        price = h.get("price") if h.get("price") is not None else price_fn(h["symbol"])
        equity = h["quantity"] * price if price is not None else 0.0
        invested += equity
        holdings[h["symbol"]] = {
            "quantity": str(h["quantity"]),
            "price": str(price) if price is not None else None,
            "average_buy_price": str(h["average_buy_price"]) if h.get("average_buy_price") is not None else None,
            "equity": f"{equity:.2f}",
        }
    cash = float(saved["cash"])
    return {
        "source": "manual",
        "holdings": holdings,
        "cash": f"{cash:.2f}",
        "buying_power": f"{cash:.2f}",
        "equity": f"{cash + invested:.2f}",
        "updated_at": saved.get("updated_at"),
    }


def get_portfolio(reader: Any = None,
                  price_fn: Callable[[str], Optional[float]] = _latest_price,
                  path: Optional[Path] = None) -> Dict[str, Any]:
    """Robinhood if a valid cached session exists, else the manual portfolio, else raise."""
    if reader is None:
        try:
            from src.robinhood_reader import RobinhoodReader
            reader = RobinhoodReader()
        except Exception:
            reader = None
    if reader is not None and reader.logged_in:
        try:
            live = {**reader.get_portfolio(), "source": "robinhood"}
            return {**live, "total_equity": round(total_equity(live), 2)}
        except Exception:
            pass  # fall through to manual rather than failing the request
    manual = manual_portfolio(price_fn, path)
    if manual is not None:
        return {**manual, "total_equity": round(total_equity(manual), 2)}
    raise PortfolioUnavailable(
        "No portfolio available: the Robinhood session is missing/expired and no manual "
        "portfolio has been saved. Re-login with `python -m src.robinhood_reader --login` "
        "or enter your holdings in the dashboard."
    )


def status(reader: Any = None, path: Optional[Path] = None) -> Dict[str, Any]:
    if reader is None:
        try:
            from src.robinhood_reader import RobinhoodReader
            reader = RobinhoodReader()
        except Exception:
            reader = None
    rh_ok = bool(reader and reader.logged_in)
    has_manual = load_manual(path) is not None
    return {
        "robinhood_session": rh_ok,
        "manual_portfolio": has_manual,
        "active_source": "robinhood" if rh_ok else ("manual" if has_manual else None),
    }
