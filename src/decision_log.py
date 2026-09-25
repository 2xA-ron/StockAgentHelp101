"""
Decision log: record what you decided (never an order) and, later, show what actually happened.

This is the app's most honest feedback loop -- it doesn't grade itself, it just remembers your calls and
the price the day you made them, then reports the real price move since. Good and bad calls both show.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ACTIONS = ("BUY", "HOLD", "SKIP", "TRIM")


def current_price(symbol: str) -> Optional[float]:
    try:
        import yfinance as yf  # type: ignore
        fi = yf.Ticker(symbol).fast_info
        p = fi.get("lastPrice") if isinstance(fi, dict) else getattr(fi, "last_price", None)
        return float(p) if p else None
    except Exception:
        return None


def with_outcome(row: Dict[str, Any]) -> Dict[str, Any]:
    """Attach today's price and the return since the decision, when the logged price allows it."""
    out = dict(row)
    now_price = current_price(row["symbol"])
    out["price_now"] = now_price
    if now_price and row.get("price"):
        out["return_since_pct"] = round((now_price / row["price"] - 1.0) * 100, 1)
    else:
        out["return_since_pct"] = None
    return out


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A short track-record readout: only decisions old enough (>=1 day) and with a computable return count,
    so a decision logged five minutes ago doesn't masquerade as a result."""
    now = datetime.now(timezone.utc)
    scored = []
    for r in rows:
        if r.get("return_since_pct") is None or not r.get("created_at"):
            continue
        try:
            age_days = (now - datetime.fromisoformat(r["created_at"]).replace(tzinfo=timezone.utc)).days
        except Exception:
            continue
        if age_days >= 1:
            scored.append(r)
    if not scored:
        return {"n": 0}
    avg = sum(r["return_since_pct"] for r in scored) / len(scored)
    return {"n": len(scored), "avg_return_pct": round(avg, 1),
            "positive": sum(1 for r in scored if r["return_since_pct"] > 0)}
