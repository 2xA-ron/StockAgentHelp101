"""
Volume outlook: is trading activity building, and is a known catalyst close?

Volume is far more predictable than price: it is strongly persistent (busy days follow busy days) and it jumps
around scheduled events such as earnings.  So this looks for three observable things and says nothing about
direction -- a volume surge can accompany a fall as easily as a rise.

  surge      today's volume vs the 20-day median (already happening)
  build-up   the last 5 days vs the 20-day median, rising (participation growing before a move)
  catalyst   an earnings date inside the next `catalyst_days`
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

import pandas as pd

CAVEAT = ("Volume tends to rise around earnings and to persist once it starts, so timing is more reliable than "
          "price forecasts -- but it says nothing about direction. A volume jump can come with a drop.")


def days_until(target: Any, today: Optional[date] = None) -> Optional[int]:
    today = today or date.today()
    try:
        d = pd.Timestamp(target).date()
    except (TypeError, ValueError):
        return None
    n = (d - today).days
    return n if n >= 0 else None


def volume_outlook(volume: pd.Series, next_earnings: Any = None, today: Optional[date] = None,
                   catalyst_days: int = 7, min_days: int = 40) -> Dict[str, Any]:
    vol = pd.Series(volume).astype(float).dropna() if volume is not None else pd.Series(dtype=float)
    vol = vol[vol > 0]
    if len(vol) < min_days:
        return {"status": "insufficient_history", "level": None, "signals": [], "caveat": CAVEAT}

    base = float(vol.iloc[-21:-1].median())            # normal day, excluding today
    if base <= 0:
        return {"status": "insufficient_history", "level": None, "signals": [], "caveat": CAVEAT}
    today_ratio = float(vol.iloc[-1]) / base
    week_ratio = float(vol.iloc[-5:].mean()) / base
    prior_week_ratio = float(vol.iloc[-10:-5].mean()) / base
    catalyst = days_until(next_earnings, today) if next_earnings is not None else None

    signals: List[str] = []
    points = 0
    if today_ratio >= 2.0:
        points += 2
        signals.append(f"Today's volume is {today_ratio:.1f}x a normal day (surge under way)")
    if week_ratio >= 1.3 and week_ratio > prior_week_ratio * 1.15:
        points += 1
        signals.append(f"Last 5 days average {week_ratio:.1f}x normal and rising (was {prior_week_ratio:.1f}x)")
    if catalyst is not None and catalyst <= catalyst_days:
        points += 2
        signals.append("Earnings today" if catalyst == 0 else f"Earnings in {catalyst} day{'s' if catalyst != 1 else ''} (volume usually jumps)")

    if points >= 3:
        level = "RISING SOON"
    elif points >= 1:
        level = "BUILDING"
    elif week_ratio < 0.7:
        level = "QUIET"
        signals.append(f"Last 5 days only {week_ratio:.1f}x normal -- little interest right now")
    else:
        level = "NORMAL"
    return {"status": "ok", "level": level, "today_ratio": round(today_ratio, 2), "week_ratio": round(week_ratio, 2),
            "days_to_earnings": catalyst, "signals": signals, "caveat": CAVEAT}


def next_earnings_date(symbol: str) -> Optional[datetime]:
    """Next scheduled earnings date from Yahoo, or None when unknown (never guessed)."""
    try:
        import yfinance as yf  # type: ignore
        cal = yf.Ticker(symbol).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        return dates[0] if dates else None
    except Exception:
        return None
