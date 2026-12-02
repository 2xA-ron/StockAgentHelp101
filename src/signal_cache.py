"""
Signal cache: the per-symbol price/news signals the monitor gathers each scan, shared with the API.

The monitor already fetches these for every holding, watchlist name and shortlist name; writing them here
lets the Plan tab answer instantly from the latest scan instead of re-fetching dozens of symbols.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.demo_data import atomic_write_text, cache_root, read_cache_text

CACHE_PATH = cache_root() / "signals.json"


def save(signals: Dict[str, Any], path: Path = CACHE_PATH) -> None:
    """Merge this scan's symbols into the cache (older symbols are kept, each with its own timestamp)."""
    try:
        existing = json.loads(read_cache_text(path)).get("symbols", {})
    except (OSError, ValueError):
        existing = {}
    now = time.time()
    for sym, value in signals.items():
        existing[sym] = {"fetched_at": now, "opportunity": _lean(value["opportunity"]), "news": _lean(value["news"])}
    atomic_write_text(path, json.dumps({"symbols": existing}, default=str))


def get(symbol: str, max_age_minutes: float = 120, path: Path = CACHE_PATH) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(opportunity, news) for `symbol` if it was gathered recently enough, else None."""
    try:
        entry = json.loads(read_cache_text(path)).get("symbols", {}).get(symbol)
    except (OSError, ValueError):
        return None
    if not entry or time.time() - entry["fetched_at"] > max_age_minutes * 60:
        return None
    return entry["opportunity"], entry["news"]


def _lean(d: Dict[str, Any]) -> Dict[str, Any]:
    """Drop bulky fields (model reports, the full headline list beyond the first few)."""
    d = dict(d or {})
    for k in ("spike_model", "backtest"):
        d.pop(k, None)
    if isinstance(d.get("headlines"), list):
        d["headlines"] = d["headlines"][:5]
    return d
