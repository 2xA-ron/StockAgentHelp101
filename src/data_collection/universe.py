"""
UniverseProvider

Pulls a broad small/mid-cap ticker universe (S&P 400 + S&P 600 constituents,
from Wikipedia) so the "underdog scout" can discover names beyond a
hand-maintained watchlist. Cached to disk with a TTL since the constituent
lists change rarely and Wikipedia shouldn't be hit on every request.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import requests

from src.demo_data import atomic_write_text, cache_file_exists, cache_root, read_cache_text

CACHE_PATH = cache_root() / "universe.json"
CACHE_TTL_SECONDS = 7 * 24 * 3600  # weekly refresh is plenty for index membership

SP400_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
SP600_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"


# Wikipedia rejects the default Python user agent (403), so identify the tool.  No personal details are sent.
USER_AGENT = "StockHelpAgent101/1.0 (personal stock research tool; reads public index constituent tables)"


def _fetch_table_symbols(url: str) -> List[str]:
    from io import StringIO

    import pandas as pd  # type: ignore

    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    symbols: List[str] = []
    for table in tables:
        for col in table.columns:
            if str(col).strip().lower() in ("symbol", "ticker symbol", "ticker"):
                symbols.extend(str(s).strip().upper() for s in table[col].dropna().tolist())
                break
    return symbols


def get_small_mid_cap_universe(refresh: bool = False) -> List[str]:
    """Return the cached (or freshly fetched) list of S&P 400/600 tickers."""
    from src.demo_data import demo_universe, is_demo_mode
    if is_demo_mode():
        return demo_universe()          # fictional small/mid-cap universe; Wikipedia is never contacted
    if not refresh and cache_file_exists(CACHE_PATH):
        try:
            cached = json.loads(read_cache_text(CACHE_PATH))
            if time.time() - cached.get("fetched_at", 0) < CACHE_TTL_SECONDS:
                return cached["symbols"]
        except Exception:
            pass  # fall through to refetch

    symbols: List[str] = []
    errors: List[str] = []
    for url in (SP400_URL, SP600_URL):
        try:
            symbols.extend(_fetch_table_symbols(url))
        except Exception as exc:
            errors.append(f"{url.rsplit('/', 1)[-1]}: {exc}")   # keep whatever the other source yielded

    symbols = sorted({s.replace(".", "-") for s in symbols if s and s.isascii()})

    if symbols:
        atomic_write_text(CACHE_PATH, json.dumps({"fetched_at": time.time(), "symbols": symbols}))
    elif cache_file_exists(CACHE_PATH):
        # Network/parse failure -- serve the stale cache rather than nothing.
        return json.loads(read_cache_text(CACHE_PATH))["symbols"]
    else:
        # Nothing fetched and nothing cached.  An empty universe must not look like "scanned 0 symbols, found none".
        raise RuntimeError("could not load the S&P 400/600 constituent lists: " + "; ".join(errors))

    return symbols
