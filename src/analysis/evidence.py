"""
Historical evidence for the price half of the alert: "cheap and starting to turn".

Question answered: across many small/mid-cap stocks over several years, what happened over the next
`horizon` trading days after a stock was >= `cheap_pct` below its 52-week high AND showed at least
`min_turning` signs of turning (MACD momentum positive, back above the 50-day average, rising volume,
a fresh MACD bullish cross)?  Compared with (a) any day for any stock and (b) merely being cheap.

Method, and what it can NOT tell you
  * Events are de-overlapped: after an event, the same stock is skipped for `horizon` days, so
    consecutive days are not counted as separate evidence.
  * Uncertainty is a bootstrap over *stocks* (whole stocks resampled), because one stock's events are related.
  * "Supported" means the 95% interval for (pattern median - any-day median) is entirely above zero.
  * SURVIVORSHIP BIAS: the universe is today's index members, i.e. stocks that survived.  Stocks that fell
    and were removed are missing, so every number here is flattered.  Read it as an upper bound.
  * The news half of the alert cannot be tested: there is no historical archive of headlines.
  * Past behaviour is not a forecast; a window of a few years spans only one or two market regimes.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.indicators import macd, sma

from src.demo_data import cache_root

EVIDENCE_PATH = cache_root() / "evidence.json"

DEFAULTS = {"horizon": 21, "cheap_pct": 15.0, "min_turning": 2, "sample_size": 300, "period": "5y",
            "bootstrap": 1000, "refresh_days": 7, "seed": 11}

LIMITATIONS = [
    "Survivorship bias: only stocks that are still index members are included, which flatters every number.",
    "The news half of the alert can't be backtested (no historical headline archive); this covers price only.",
    "A few years is one or two market regimes; past behaviour is not a forecast.",
]


def event_returns(close: pd.Series, volume: pd.Series, horizon: int, cheap_pct: float, min_turning: int) -> Dict[str, np.ndarray]:
    """Forward `horizon`-day returns for one stock: after pattern events, after 'cheap' days, and after sampled any-days."""
    close = close.astype(float)
    if len(close) < 300:
        return {"pattern": np.array([]), "cheap": np.array([]), "any": np.array([])}
    high = close.rolling(252, min_periods=200).max()
    drawdown = (close / high - 1.0) * 100.0
    macd_line, signal_line, hist_line = macd(close)
    ma50 = sma(close, 50)
    vol_ratio = volume / volume.rolling(20).mean()
    cross_up = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
    turning = ((hist_line > 0).astype(int) + (close > ma50).astype(int) + (vol_ratio >= 1.2).astype(int) + cross_up.astype(int))
    fwd = close.shift(-horizon) / close - 1.0

    cheap = (drawdown <= -cheap_pct) & fwd.notna()
    pattern = cheap & (turning >= min_turning)

    def thin(mask: pd.Series) -> np.ndarray:
        """De-overlap: take an event, then skip `horizon` days before allowing another for this stock."""
        out, next_ok = [], 0
        for i, hit in enumerate(mask.values):
            if hit and i >= next_ok:
                out.append(fwd.values[i])
                next_ok = i + horizon
        return np.array(out, dtype=float)

    anyday = fwd.dropna()
    return {"pattern": thin(pattern), "cheap": thin(cheap), "any": anyday.values[::horizon].astype(float)}


def _summary(x: np.ndarray) -> Dict[str, Any]:
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "median_pct": round(float(np.median(x)) * 100, 2), "mean_pct": round(float(np.mean(x)) * 100, 2),
            "pct_positive": round(float((x > 0).mean()) * 100, 1), "pct_up_5": round(float((x > 0.05).mean()) * 100, 1),
            "p10_pct": round(float(np.percentile(x, 10)) * 100, 2), "p90_pct": round(float(np.percentile(x, 90)) * 100, 2)}


def _bootstrap_edge(per_stock: Dict[str, Dict[str, np.ndarray]], key: str, base: str, n_boot: int, seed: int) -> Optional[Dict[str, Any]]:
    """95% interval for median(key events) - median(base events), resampling whole stocks."""
    tickers = [t for t, d in per_stock.items() if len(d[key]) or len(d[base])]
    if len(tickers) < 20:
        return None
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(tickers), size=len(tickers), replace=True)
        a = np.concatenate([per_stock[tickers[i]][key] for i in pick])
        b = np.concatenate([per_stock[tickers[i]][base] for i in pick])
        if len(a) >= 5 and len(b) >= 5:
            diffs.append(np.median(a) - np.median(b))
    if len(diffs) < n_boot * 0.5:
        return None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"low_pct": round(float(lo) * 100, 2), "high_pct": round(float(hi) * 100, 2)}


def edge_verdict(edge_vs_any: Optional[Dict[str, Any]], edge_vs_cheap: Optional[Dict[str, Any]], n_events: int) -> str:
    """
    edge            beats an average day AND beats merely being cheap (both 95% intervals above zero)
    cheapness_only  beats an average day, but the turning signals add no reliable edge over just being cheap
    no_edge         does not reliably beat an average day
    insufficient    too few events to say
    """
    if edge_vs_any is None or n_events < 30:
        return "insufficient"
    if edge_vs_any["low_pct"] <= 0:
        return "no_edge"
    if edge_vs_cheap is not None and edge_vs_cheap["low_pct"] > 0:
        return "edge"
    return "cheapness_only"


def build_evidence(histories: Dict[str, pd.DataFrame], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = {**DEFAULTS, **(cfg or {})}
    per_stock = {}
    for sym, h in histories.items():
        try:
            per_stock[sym] = event_returns(h["Close"], h["Volume"], cfg["horizon"], cfg["cheap_pct"], cfg["min_turning"])
        except Exception:
            continue
    pooled = {k: np.concatenate([d[k] for d in per_stock.values()]) if per_stock else np.array([]) for k in ("pattern", "cheap", "any")}
    pattern, anyday = _summary(pooled["pattern"]), _summary(pooled["any"])
    edge = _bootstrap_edge(per_stock, "pattern", "any", cfg["bootstrap"], cfg["seed"])
    edge_cheap = _bootstrap_edge(per_stock, "pattern", "cheap", cfg["bootstrap"], cfg["seed"] + 1)
    verdict = edge_verdict(edge, edge_cheap, pattern.get("n", 0))
    stocks_with_events = sum(1 for d in per_stock.values() if len(d["pattern"]))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "horizon_days": cfg["horizon"], "cheap_pct": cfg["cheap_pct"], "min_turning": cfg["min_turning"],
        "stocks": len(per_stock), "stocks_with_events": stocks_with_events, "period": cfg["period"],
        "pattern": pattern, "cheap_only": _summary(pooled["cheap"]), "any_day": anyday,
        "edge_vs_any_day": edge, "edge_vs_cheap_only": edge_cheap, "verdict": verdict,
        "limitations": LIMITATIONS,
    }


def run_study(cfg: Optional[Dict[str, Any]] = None, universe: Optional[List[str]] = None, downloader=None,
              path: Path = EVIDENCE_PATH) -> Dict[str, Any]:
    cfg = {**DEFAULTS, **(cfg or {})}
    if universe is None:
        from src.data_collection.universe import get_small_mid_cap_universe
        universe = get_small_mid_cap_universe()
    if downloader is None:
        from src.wide_scan import download_histories as downloader
    random.Random(cfg["seed"]).shuffle(universe := list(universe))
    sample = universe[: cfg["sample_size"]]
    started = time.time()
    result = build_evidence(downloader(sample, 100, cfg["period"]), cfg)
    result["seconds"] = round(time.time() - started, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return result


def load_evidence(path: Path = EVIDENCE_PATH) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(data["generated_at"])).total_seconds() / 86400
    except (OSError, ValueError, KeyError):
        return None
    return {**data, "age_days": round(age, 1)}


def is_stale(cfg: Optional[Dict[str, Any]] = None, path: Path = EVIDENCE_PATH) -> bool:
    cfg = {**DEFAULTS, **(cfg or {})}
    current = load_evidence(path)
    return current is None or current["age_days"] >= cfg["refresh_days"]


if __name__ == "__main__":
    print(json.dumps(run_study(), indent=2))
