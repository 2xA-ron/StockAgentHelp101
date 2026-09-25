"""
Wide scan: find underdog candidates across the whole small/mid-cap universe, cheaply.

Stage 1 (this module): download one year of daily prices for every stock in the S&P 400/600 (about a thousand,
in bulk, a couple of minutes) and score each on price action alone.  Keep the cheapest, best-setting-up names
as a shortlist.  No news, no per-stock fundamentals: that is what makes it fast.
Stage 2 (src/monitor.py): the regular monitor loop then checks news, fundamentals and your portfolio limits for
the shortlist, every scan, alongside your holdings and watchlist.

The shortlist is persisted so a restart doesn't repeat the download, and it is refreshed at most once a day
(prices move slowly; news is what changes hour to hour).
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from src.demo_data import cache_root

SHORTLIST_PATH = cache_root() / "shortlist.json"

DEFAULTS = {
    "enabled": True,
    "shortlist_size": 30,        # how many names go on to the news/fundamentals stage
    "interval_hours": 24,        # refresh the shortlist at most this often
    "min_off_high_pct": 15,      # must be at least this far below the 52-week high to be considered
    "chunk_size": 100,           # tickers per download request
}


def download_histories(symbols: List[str], chunk_size: int = 100, period: str = "1y") -> Dict[str, pd.DataFrame]:
    """Daily Close/Volume per symbol (default one year), downloaded in bulk; symbols with no data are omitted."""
    import yfinance as yf  # type: ignore

    out: Dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        try:
            df = yf.download(chunk, period=period, interval="1d", group_by="ticker", auto_adjust=True,
                             progress=False, threads=True)
        except Exception as exc:               # one bad chunk must not lose the rest
            print(f"[wide-scan] chunk {i // chunk_size} failed: {exc}", flush=True)
            continue
        if df is None or df.empty:
            continue
        available = set(df.columns.get_level_values(0))
        for sym in chunk:
            if sym in available:
                hist = df[sym][["Close", "Volume"]].dropna(subset=["Close"])
                if len(hist):
                    out[sym] = hist
    return out


def rank_prefilter(histories: Dict[str, pd.DataFrame], cfg: Optional[Dict[str, Any]] = None,
                   analyzer: Any = None) -> List[Dict[str, Any]]:
    """Pure: score each price history and return the cheapest, best-setting-up names, best first."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if analyzer is None:
        from src.analysis.opportunity import OpportunityAnalyzer
        analyzer = OpportunityAnalyzer(use_ml=False)

    rows = []
    for sym, hist in histories.items():
        if hist is None or len(hist) < 200:            # need a 200-day average; recent IPOs have too little history
            continue
        try:
            sig = analyzer.compute_signals(hist, None)
        except Exception:
            continue
        score = sig.get("opportunity_score")
        off_high = (sig.get("valuation") or {}).get("off_52w_high_pct")
        if sig.get("status") != "ok" or score is None or off_high is None:
            continue
        if not (math.isfinite(score) and math.isfinite(off_high)):
            continue
        if off_high > -cfg["min_off_high_pct"]:
            continue                                     # not cheap enough to be an underdog
        tech = sig.get("technical") or {}
        turning = turning_signals(tech)
        rows.append({
            "symbol": sym, "score": round(float(score), 1), "off_high_pct": round(float(off_high), 1),
            "price": sig.get("latest_price"), "rsi": tech.get("rsi_14"), "volume_ratio": tech.get("volume_ratio"),
            "turning": turning, "reasons": (sig.get("reasons") or [])[:3],
        })
    # Price-only scores tie a lot.  Break ties by how many signs the stock has stopped falling (not by how far
    # it has fallen: "deepest drawdown" finds broken companies as often as underdogs), then by volume.
    rows.sort(key=lambda r: (-r["score"], -len(r["turning"]), -(r["volume_ratio"] or 0), r["off_high_pct"]))
    return rows[: cfg["shortlist_size"]]


def turning_signals(technical: Dict[str, Any]) -> List[str]:
    """Plain-language signs that a beaten-down stock has stopped falling."""
    out = []
    if technical.get("macd_bullish_cross"):
        out.append("MACD bullish cross")
    if (technical.get("macd_hist") or 0) > 0:
        out.append("MACD momentum positive")
    if technical.get("above_50d_ma"):
        out.append("back above 50-day average")
    if (technical.get("volume_ratio") or 0) >= 1.2:
        out.append("rising volume")
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_wide_scan(cfg: Optional[Dict[str, Any]] = None, universe: Optional[List[str]] = None,
                  downloader: Callable[..., Dict[str, pd.DataFrame]] = download_histories,
                  path: Path = SHORTLIST_PATH) -> Dict[str, Any]:
    """Download prices for the whole universe, rank them, persist and return the shortlist."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if universe is None:
        from src.data_collection.universe import get_small_mid_cap_universe
        universe = get_small_mid_cap_universe()
    started = time.time()
    histories = downloader(universe, cfg["chunk_size"])
    candidates = rank_prefilter(histories, cfg)
    result = {
        "generated_at": _now_iso(), "universe_size": len(universe), "with_history": len(histories),
        "seconds": round(time.time() - started, 1), "candidates": candidates,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return result


def load_shortlist(path: Path = SHORTLIST_PATH) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(data["generated_at"])).total_seconds() / 3600
    except (KeyError, ValueError):
        return None
    return {**data, "age_hours": round(age, 1)}


def is_stale(cfg: Optional[Dict[str, Any]] = None, path: Path = SHORTLIST_PATH) -> bool:
    cfg = {**DEFAULTS, **(cfg or {})}
    current = load_shortlist(path)
    return current is None or current["age_hours"] >= cfg["interval_hours"]


def shortlist_symbols(path: Path = SHORTLIST_PATH) -> List[str]:
    current = load_shortlist(path)
    return [c["symbol"] for c in (current or {}).get("candidates", [])]
