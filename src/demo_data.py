"""
Demo data provider and isolation layer.

When DEMO_MODE is enabled (env var DEMO_MODE=true), the app runs fully offline on deterministic,
synthetic data: fictional companies and tickers, generated prices/financials/filings/headlines and a
seeded fictional portfolio.  This module is the single source of that data, and the single place that

  * refuses to start if production credentials or production infrastructure are configured
    (fail closed: names of the offending variables are reported, never their values);
  * keeps all demo state in memory (see "demo state: in memory only" below): the demo persists nothing
    to disk, so it cannot read, overwrite or create another application's files;
  * installs a last-resort, in-process outbound-network guard (only loopback, and the dashboard's own
    API host, may be reached through Python sockets), so a code path that was not given a fixture fails
    loudly instead of silently calling a real service.  It is not OS-level isolation and not DNS
    protection: see install_network_guard() for exactly what it does and does not cover;
  * replaces the third-party market-data client (yfinance) with a synthetic module, so every caller
    elsewhere keeps working unmodified.

Design notes
  * Every instrument has ONE canonical daily price history (DAYS business days).  Every period
    ("5d", "1y", "2y", ...), every endpoint and every derived figure (portfolio value, chart, setup
    score, 52-week range, current price) is a slice of that one series, so the same stock can never
    show two different prices.
  * Values depend only on the symbol (seeded from a SHA-256 of fixed strings), not on the date, the
    process, PYTHONHASHSEED or call order.  Dates are labels: the series always ends on the latest
    business day, so "recent" logic (news age, earnings dates) keeps working.
  * Each instrument is given a scenario (a steady uptrend, a pullback that is turning up, a position
    past its stop-loss, ...) so the demo shows every verdict the app can give, not random noise.
  * Tickers outside the fictional universe return no data (as yfinance does for an unknown symbol):
    the demo never shows a synthetic price under a real company's ticker.

Fictional tickers and company names were checked against the US listed-securities directory
(Nasdaq Trader `nasdaqtraded.txt`, 2026-12-01): none collide.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import threading
import tempfile
import time
import types
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


_TRUE = ("1", "true", "yes", "on")


def is_demo_mode() -> bool:
    return os.getenv("DEMO_MODE", "false").strip().lower() in _TRUE


def public_mode_requested() -> bool:
    """DEMO_PUBLIC is set: the restricted, read-only variant of the demo meant for public hosting."""
    return os.getenv("DEMO_PUBLIC", "false").strip().lower() in _TRUE


def is_public_mode() -> bool:
    """Read-only public demo: visitors can explore and calculate, but nothing changes the shared demo state.

    Public mode exists only on top of demo mode; check_public_mode() refuses DEMO_PUBLIC without DEMO_MODE."""
    return public_mode_requested() and is_demo_mode()


def check_public_mode() -> None:
    """Fail closed: DEMO_PUBLIC without DEMO_MODE would run the real app believing it is restricted."""
    if public_mode_requested() and not is_demo_mode():
        raise DemoIsolationError(
            "DEMO_PUBLIC requires DEMO_MODE=true: the read-only public mode exists only for the synthetic demo."
        )


_REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- demo state: in memory only
#
# In demo mode the app persists nothing to disk.  Everything the full app keeps in its .cache/ folder
# (portfolio, signals, shortlist, evidence, model, universe and innovation caches) lives in a per-process,
# in-memory store, reached through the same functions the full app uses for its cache files; the database is
# an in-memory SQLite database (src/db/database.py).  The API builds the deterministic starting state when it
# starts (backend/main.py), and restarting it is the demo's reset.  Nothing is read from or written to a cache
# folder (including any .cache_demo/ left by an earlier version), so there is no filesystem state to protect.
#
# Demo cache paths are rooted at DEMO_STATE_ROOT, a name under /dev/null: no file can ever be created there,
# so code that bypassed these functions would fail loudly instead of falling back to real storage.  These
# functions refuse any other path in demo mode.  Outside demo mode they keep the app's path-based behaviour.

DEMO_STATE_ROOT = Path("/dev/null/stockhelpagent-demo-state")

_demo_state: Dict[str, Tuple[bytes, float]] = {}        # file name -> (content, time written)
_demo_state_lock = threading.Lock()
_demo_state_frozen = False                               # public mode: no change after the starting state is built


class PublicDemoReadOnly(RuntimeError):
    """Something tried to change the shared demo state in the read-only public demo."""


def freeze_demo_state() -> None:
    """Public mode: from now on the in-memory store refuses every write and removal (see backend/main.py, which
    also makes the in-memory database read-only).  A code path that would change shared state fails loudly."""
    global _demo_state_frozen
    if not is_public_mode():
        raise RuntimeError("freeze_demo_state() is for the read-only public demo only")
    with _demo_state_lock:
        _demo_state_frozen = True


def demo_state_frozen() -> bool:
    return _demo_state_frozen


def _refuse_if_frozen(key: str) -> None:
    if _demo_state_frozen:
        raise PublicDemoReadOnly(f"the public demo is read-only; refusing to change {key}")


def cache_root() -> Path:
    """Where cached signals/universe/models/portfolio live: the live app's .cache folder, or in demo mode the
    virtual root of the in-memory state.  Read and write through the functions below, never the path itself."""
    return DEMO_STATE_ROOT if is_demo_mode() else _REPO_ROOT / ".cache"


def _demo_key(path: Any) -> Optional[str]:
    """The in-memory key for `path` in demo mode; None outside demo mode (ordinary file behaviour)."""
    if not is_demo_mode():
        return None
    target = Path(path)
    if target.parent != DEMO_STATE_ROOT or target.name in ("", ".", ".."):
        raise DemoIsolationError(f"demo mode keeps its state in memory and never touches files; refusing {target}")
    return target.name


def atomic_write_bytes(path: Any, data: bytes) -> None:
    """Replace a cache file atomically: a temporary file next to it, renamed into place (a symlink at the
    destination is replaced, not followed).  Demo mode: an in-memory value, no file."""
    key = _demo_key(path)
    if key is not None:
        with _demo_state_lock:
            _refuse_if_frozen(key)
            _demo_state[key] = (bytes(data), time.time())
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Any, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def read_cache_bytes(path: Any) -> bytes:
    """A cache file's content; FileNotFoundError if there is none (in demo mode: nothing stored yet)."""
    key = _demo_key(path)
    if key is None:
        return Path(path).read_bytes()
    with _demo_state_lock:
        entry = _demo_state.get(key)
    if entry is None:
        raise FileNotFoundError(f"no demo state stored for {key}")
    return entry[0]


def read_cache_text(path: Any) -> str:
    return read_cache_bytes(path).decode("utf-8")


def cache_file_exists(path: Any) -> bool:
    key = _demo_key(path)
    if key is None:
        return Path(path).exists()
    with _demo_state_lock:
        return key in _demo_state


def cache_file_mtime(path: Any) -> Optional[float]:
    key = _demo_key(path)
    if key is None:
        try:
            return Path(path).stat().st_mtime
        except FileNotFoundError:
            return None
    with _demo_state_lock:
        entry = _demo_state.get(key)
    return entry[1] if entry else None


def remove_cache_file(path: Any) -> None:
    key = _demo_key(path)
    if key is None:
        Path(path).unlink(missing_ok=True)
        return
    with _demo_state_lock:
        _refuse_if_frozen(key)
        _demo_state.pop(key, None)


def demo_state_keys() -> List[str]:
    """Names currently held in the in-memory demo state (diagnostics and tests)."""
    with _demo_state_lock:
        return sorted(_demo_state)


# --------------------------------------------------------------------------- isolation

class DemoIsolationError(RuntimeError):
    """Demo mode was started with production credentials or infrastructure configured."""


class DemoNetworkBlocked(ConnectionError):
    """An outbound connection was attempted while demo mode is on."""


# Every environment variable through which this codebase can reach a real account, a hosted model,
# a real database/broker, a push service or a real portfolio file.  In demo mode a non-empty value
# for any of them stops the process before anything else is imported.
PRODUCTION_ENV_VARS: Tuple[str, ...] = (
    "ROBINHOOD_USERNAME", "ROBINHOOD_PASSWORD",           # brokerage account
    "HF_TOKEN", "CHAT_API_KEY", "CHAT_BASE_URL",          # hosted / external LLM endpoint
    "GITHUB_TOKEN", "NEWS_API_KEY",                        # third-party data APIs
    "NTFY_URL",                                            # push notifications
    "DATABASE_URL", "REDIS_URL",                           # production database / broker
    "MANUAL_PORTFOLIO_FILE",                               # a real portfolio file
)


def production_settings_present(environ: Optional[Dict[str, str]] = None) -> List[str]:
    """Names (never values) of production settings that are set to a non-empty value."""
    env = os.environ if environ is None else environ
    return [name for name in PRODUCTION_ENV_VARS if str(env.get(name, "")).strip()]


def assert_isolated(environ: Optional[Dict[str, str]] = None) -> None:
    present = production_settings_present(environ)
    if present:
        raise DemoIsolationError(
            "DEMO_MODE is on but production settings are configured: " + ", ".join(present)
            + ". The demo refuses to start with real credentials or infrastructure in its environment. "
              "Start it with ./start_demo.sh (which launches with a clean environment) or unset them."
        )


_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
BLOCKED_ATTEMPTS: List[str] = []           # every blocked destination, for tests and diagnostics
_guard_lock = threading.Lock()


def _allowed_extra_hosts() -> set:
    """The dashboard talks to its own API (API_URL); that host is an intended, internal connection.

    In demo mode API_URL must be a well-formed, absolute http(s) URL whose host is a loopback address.
    Scheme-less, credential-bearing, whitespace-padded, unparseable or otherwise malformed values stop the
    process at startup (the value itself is never echoed: it could carry credentials).
    """
    from urllib.parse import urlsplit
    raw = os.environ.get("API_URL")
    if not raw:
        return set()

    def malformed(reason: str) -> DemoIsolationError:
        return DemoIsolationError(f"DEMO_MODE API_URL is malformed ({reason}): it must be an absolute http(s) URL "
                                  "with a loopback host, such as http://127.0.0.1:8011")

    if "\\" in raw or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise malformed("whitespace, control characters or backslashes")
    try:
        parts = urlsplit(raw)
        parts.port                                    # raises ValueError for a non-numeric or out-of-range port
    except ValueError:
        raise malformed("unparseable host or port") from None
    if parts.scheme not in ("http", "https"):
        raise malformed("the scheme must be http or https")
    if not parts.hostname:
        raise malformed("no host")
    if parts.username is not None or parts.password is not None:
        raise malformed("credentials are not allowed in the URL")
    if not _is_allowed_host(parts.hostname, set()):
        raise DemoIsolationError("DEMO_MODE API_URL must point to a loopback address")
    return {parts.hostname.lower()}


def _is_allowed_host(host: Any, extra: set) -> bool:
    import ipaddress
    if host is None:
        return True                                   # passive bind (servers listening), not a connection
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("ascii", "ignore")
    host = str(host).strip().strip("[]").lower()
    if host in ("", "0.0.0.0", "::") or host in _LOCAL_NAMES or host in extra:
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _block(host: Any) -> DemoNetworkBlocked:
    with _guard_lock:
        BLOCKED_ATTEMPTS.append(str(host))
    print(f"[demo] blocked an outbound connection to {host!s}: demo mode never contacts external services",
          file=sys.stderr, flush=True)
    return DemoNetworkBlocked(f"blocked by demo mode: outbound network access to {host!s} is disabled")


def install_network_guard() -> None:
    """A last-resort, IN-PROCESS guard: refuse outbound connections and getaddrinfo() lookups for anything
    but loopback (and the dashboard's own loopback API host).  It is not network isolation.

    What it covers: connect()/connect_ex() on Python socket objects and socket.getaddrinfo().  That is
    what requests/urllib3, urllib, http.client, httpx and asyncio use, including for redirects they follow,
    so an unexpected call fails loudly before any request (or API-key header) is sent.

    What it does NOT cover:
      * other resolver functions (socket.gethostbyname, gethostbyname_ex, gethostbyaddr), so it is not
        DNS protection, and UDP sendto() on a socket that never called connect();
      * the C-level _socket.socket type, child processes, and native libraries with their own network
        stack (which is why the yfinance client, built on libcurl, is never imported in demo mode);
      * anything outside this Python process.
    For an OS-level check, see "Demo isolation" in the README: run the test suite in a network namespace
    with only loopback up.  Even that may still resolve names through a host resolver reached over a Unix
    socket (e.g. systemd-resolved), so it is evidence of no outbound connections, not of zero egress.
    """
    import socket
    if getattr(socket, "__demo_guard__", False):
        return
    extra = _allowed_extra_hosts()
    original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo

    def _check(sock: "socket.socket", address: Any) -> None:
        if getattr(socket, "AF_UNIX", None) is not None and sock.family == socket.AF_UNIX:
            return
        host = address[0] if isinstance(address, tuple) else address
        if not _is_allowed_host(host, extra):
            raise _block(host)

    def connect(self, address):                       # type: ignore[no-untyped-def]
        _check(self, address)
        return original_connect(self, address)

    def connect_ex(self, address):                    # type: ignore[no-untyped-def]
        _check(self, address)
        return original_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):           # type: ignore[no-untyped-def]
        if not _is_allowed_host(host, extra):
            raise _block(host)
        return original_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = connect                   # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex             # type: ignore[method-assign]
    socket.getaddrinfo = getaddrinfo                  # type: ignore[assignment]
    socket.__demo_guard__ = True                      # type: ignore[attr-defined]


def _disable_dotenv() -> None:
    """Demo mode never reads a .env file, whoever asks: make python-dotenv a no-op in this process."""
    try:
        import dotenv  # type: ignore
    except ImportError:
        return
    if getattr(dotenv, "__demo_disabled__", False):
        return

    def _no_load(*_args: Any, **_kwargs: Any) -> bool:
        return False

    dotenv.load_dotenv = _no_load                      # type: ignore[assignment]
    dotenv.__demo_disabled__ = True                    # type: ignore[attr-defined]


def _no_temporary_files() -> None:
    """Stop libraries from creating temporary files on the demo's behalf (the demo writes no files at all).

    * joblib (used by scikit-learn) creates a POSIX semaphore in /dev/shm when it is first imported, to test
      whether it could run worker processes.  JOBLIB_MULTIPROCESSING=0 tells it not to; it then runs
      serially, which is what the demo does anyway.  This must happen before joblib is imported, i.e. here.
    * Python 3.14 chooses multiprocessing's default start method by probing for a writable temporary
      directory: it creates and deletes files in $TMPDIR, /tmp, /var/tmp, /usr/tmp and, if none of those is
      writable, the current working directory.  scikit-learn reaches that probe on every model fit (through
      joblib), even when nothing runs in parallel.  Fixing the start method up front ("spawn", which needs no
      temporary directory) skips the probe.  The demo starts no worker processes.
    """
    os.environ["JOBLIB_MULTIPROCESSING"] = "0"
    import multiprocessing
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass                                          # the hosting process already chose one


# --------------------------------------------------------------------------- fictional universe

@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    sector: str
    industry: str
    price: float                     # latest close: the canonical series ends exactly here
    scenario: str                    # price-path shape for the last trading year (see _SHAPES)
    news: str                        # headline pattern (see _news_plan)
    market_cap: int
    fundamentals: Dict[str, float] = field(default_factory=dict)
    salt: str = ""                   # picks a noise realisation; fixed per instrument


_B = 1_000_000_000

# Holdings and watchlist: hand-specified so the demo shows each verdict the app can give.
_CORE: List[Instrument] = [
    Instrument("VLMR", "Velmora Semiconductor Corp", "Technology", "Semiconductors", 118.40, "uptrend", "positive",
               38 * _B, dict(pe=31.5, fpe=26.0, peg=1.6, pb=7.2, de=28.0, roe=0.27, rg=0.21, eg=0.18, pm=0.24)),
    Instrument("QNTX", "Quintrex Software Inc", "Technology", "Software - Application", 41.20, "stop_loss", "negative",
               6 * _B, dict(pe=44.0, fpe=35.0, peg=2.4, pb=5.1, de=62.0, roe=0.06, rg=0.04, eg=-0.12, pm=0.05)),
    Instrument("HRBL", "Harborlite Energy Systems Inc", "Utilities", "Utilities - Renewable", 27.35, "pullback_turning",
               "positive", 4 * _B, dict(pe=14.2, fpe=12.5, peg=0.8, pb=1.9, de=74.0, roe=0.13, rg=0.18, eg=0.21, pm=0.17)),
    Instrument("CRVN", "Corvane Logistics Inc", "Industrials", "Integrated Freight & Logistics", 63.10,
               "pullback_turning", "heating_up", 7 * _B,
               dict(pe=13.1, fpe=11.8, peg=0.7, pb=2.3, de=55.0, roe=0.16, rg=0.17, eg=0.19, pm=0.16)),
    Instrument("LMTH", "Lumethra Therapeutics Inc", "Healthcare", "Biotechnology", 18.75, "downtrend", "neutral",
               2 * _B, dict(pe=-1.0, fpe=-1.0, peg=-1.0, pb=3.4, de=12.0, roe=-0.22, rg=0.35, eg=-0.40, pm=-0.30)),
    Instrument("PLXO", "Pellaxo Foods Inc", "Consumer Defensive", "Packaged Foods", 52.60, "range", "neutral",
               12 * _B, dict(pe=19.5, fpe=18.0, peg=2.2, pb=3.0, de=88.0, roe=0.15, rg=0.03, eg=0.04, pm=0.09)),
    Instrument("ZNDR", "Zandria Robotics Corp", "Technology", "Specialty Industrial Machinery", 96.80, "overbought",
               "positive", 15 * _B, dict(pe=52.0, fpe=40.0, peg=2.6, pb=9.5, de=20.0, roe=0.19, rg=0.29, eg=0.33, pm=0.14)),
    Instrument("OBRN", "Obrenna Financial Group", "Financial Services", "Banks - Regional", 33.90, "deep_value", "quiet",
               5 * _B, dict(pe=9.1, fpe=8.7, peg=1.1, pb=0.9, de=0.0, roe=0.10, rg=0.02, eg=0.03, pm=0.24)),
]

# Small/mid-cap scout universe: fundamentals drawn per instrument from a seeded generator.
_SCOUT_SPEC: List[Tuple[str, str, str, str, str, str]] = [
    ("ALVQ", "Alvaquin Materials Corp", "Basic Materials", "Specialty Chemicals", "pullback_turning", "positive"),
    ("BRZQ", "Brezanto Industrial Inc", "Industrials", "Industrial Distribution", "deep_value", "neutral"),
    ("CYLQ", "Cylvane Medical Inc", "Healthcare", "Medical Devices", "pullback_turning", "neutral"),
    ("DORX", "Dorrexa Networks Inc", "Technology", "Communication Equipment", "uptrend", "positive"),
    ("EQVZ", "Equivane Insurance Group", "Financial Services", "Insurance - Property & Casualty", "range", "quiet"),
    ("FENQ", "Fenquist Chemicals Inc", "Basic Materials", "Chemicals", "downtrend", "negative"),
    ("GLZR", "Glazera Packaging Corp", "Consumer Cyclical", "Packaging & Containers", "pullback_turning", "positive"),
    ("HVNX", "Havenix Healthcare Inc", "Healthcare", "Medical Care Facilities", "range", "neutral"),
    ("IRQL", "Irquel Aerospace Corp", "Industrials", "Aerospace & Defense", "uptrend", "neutral"),
    ("JXTA", "Juxtara Retail Inc", "Consumer Cyclical", "Specialty Retail", "deep_value", "negative"),
    ("KVRZ", "Kevrazo Mining Corp", "Basic Materials", "Other Industrial Metals", "pullback_turning", "neutral"),
    ("LNQX", "Linquox Semiconductor Inc", "Technology", "Semiconductor Equipment", "overbought", "positive"),
    ("MZRL", "Mazurel Apparel Inc", "Consumer Cyclical", "Apparel Retail", "downtrend", "neutral"),
    ("NVQT", "Novaquent Biotech Inc", "Healthcare", "Biotechnology", "deep_value", "quiet"),
    ("OZLN", "Ozlena Water Utilities Inc", "Utilities", "Utilities - Regulated Water", "range", "quiet"),
    ("PQRN", "Pequarn Freight Inc", "Industrials", "Trucking", "pullback_turning", "positive"),
    ("QVLD", "Quvaldi Software Inc", "Technology", "Software - Infrastructure", "uptrend", "positive"),
    ("RZNT", "Rezanto Restaurants Inc", "Consumer Cyclical", "Restaurants", "range", "neutral"),
    ("SXQL", "Saxquil Steel Corp", "Basic Materials", "Steel", "deep_value", "neutral"),
    ("TQVR", "Tequaver Telecom Inc", "Communication Services", "Telecom Services", "downtrend", "quiet"),
    ("UVZA", "Uvaza Solar Inc", "Technology", "Solar", "pullback_turning", "neutral"),
    ("VQNT", "Vaquento Bank Corp", "Financial Services", "Banks - Regional", "range", "quiet"),
    ("WZRL", "Wezral Hotels Inc", "Consumer Cyclical", "Lodging", "uptrend", "neutral"),
    ("XQLT", "Xaquelt Instruments Inc", "Technology", "Scientific & Technical Instruments", "pullback_turning", "positive"),
    ("YVNQ", "Yevanq Gaming Inc", "Consumer Cyclical", "Gambling", "overbought", "neutral"),
    ("ZQLR", "Zaqueler Pharma Inc", "Healthcare", "Drug Manufacturers - Specialty", "deep_value", "neutral"),
    ("BQTX", "Boquetix Devices Inc", "Technology", "Electronic Components", "range", "neutral"),
    ("CQRV", "Cequarv Construction Inc", "Industrials", "Engineering & Construction", "pullback_turning", "neutral"),
    ("DQNL", "Daquinel Media Inc", "Communication Services", "Entertainment", "downtrend", "negative"),
    ("FQRZ", "Faquirez Auto Parts Inc", "Consumer Cyclical", "Auto Parts", "deep_value", "quiet"),
]


def _seed_for(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(digest, 16) % (2 ** 32)


def _scout_instrument(spec: Tuple[str, str, str, str, str, str]) -> Instrument:
    symbol, name, sector, industry, scenario, news = spec
    rnd = random.Random(_seed_for("fundamentals", symbol))
    good = scenario in ("pullback_turning", "uptrend")
    fundamentals = dict(
        pe=round(rnd.uniform(9, 18) if good else rnd.uniform(14, 48), 1),
        fpe=round(rnd.uniform(8, 30), 1),
        peg=round(rnd.uniform(0.6, 0.95) if good else rnd.uniform(1.1, 3.0), 2),
        pb=round(rnd.uniform(0.8, 6), 2),
        de=round(rnd.uniform(5, 140), 1),
        roe=round(rnd.uniform(0.04, 0.24), 3),
        rg=round(rnd.uniform(0.08, 0.30) if good else rnd.uniform(-0.08, 0.10), 3),
        eg=round(rnd.uniform(0.06, 0.32) if good else rnd.uniform(-0.25, 0.08), 3),
        pm=round(rnd.uniform(0.08, 0.22), 3),
    )
    return Instrument(symbol, name, sector, industry, round(rnd.uniform(8, 140), 2), scenario, news,
                      int(rnd.uniform(0.4, 8.5) * _B), fundamentals)


INSTRUMENTS: Dict[str, Instrument] = {i.symbol: i for i in _CORE + [_scout_instrument(s) for s in _SCOUT_SPEC]}

DEMO_HOLDINGS = ("VLMR", "QNTX", "HRBL")
DEMO_WATCHLIST = ("CRVN", "LMTH", "PLXO", "ZNDR", "OBRN")
SCOUT_UNIVERSE = tuple(s[0] for s in _SCOUT_SPEC)


def is_demo_symbol(symbol: str) -> bool:
    return str(symbol).strip().upper() in INSTRUMENTS


def demo_symbols() -> List[str]:
    return list(INSTRUMENTS)


def company_name(symbol: str) -> Optional[str]:
    inst = INSTRUMENTS.get(str(symbol).upper())
    return inst.name if inst else None


def demo_universe() -> List[str]:
    """The fictional small/mid-cap universe that stands in for the S&P 400/600 constituent lists."""
    return list(SCOUT_UNIVERSE)


def demo_portfolio() -> Dict[str, Any]:
    """The seeded fictional portfolio: one position to add to, one to hold, one past its stop-loss."""
    return {
        "cash": 1450.0,
        "holdings": [
            {"symbol": "VLMR", "quantity": 6, "average_buy_price": 96.10},     # up, near its cap: HOLD
            {"symbol": "QNTX", "quantity": 14, "average_buy_price": 48.90},    # down ~16%, past the 10% stop: REVIEW
            {"symbol": "HRBL", "quantity": 18, "average_buy_price": 25.40},    # setup turning up, room to add: ADD
        ],
    }


def apply_demo_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay the demo's universe on config.yaml (demo mode only).  config.yaml itself is unchanged."""
    if not is_demo_mode():
        return config
    cfg = dict(config or {})
    cfg["watchlist"] = list(DEMO_WATCHLIST)
    monitor = dict(cfg.get("monitor") or {})
    monitor["pause_between_symbols_s"] = 0          # the pause exists to be polite to free public sources
    cfg["monitor"] = monitor
    return cfg


# --------------------------------------------------------------------------- canonical price history

DAYS = 2520                                         # ten years of business days: the longest period any caller asks for
_PERIOD_DAYS = {"1d": 1, "5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "ytd": None, "1y": 252, "2y": 504,
                "5y": 1260, "10y": 2520, "max": 2520}
CHART_PERIODS = frozenset(_PERIOD_DAYS)              # every period the synthetic history can serve
_TAIL = 260                                         # the shaped final trading year

# Level relative to the final price, at fractions of the final trading year.
_SHAPES: Dict[str, List[Tuple[float, float]]] = {
    "uptrend": [(0.0, 0.74), (0.3, 0.83), (0.55, 0.86), (0.8, 0.94), (1.0, 1.0)],
    "pullback_turning": [(0.0, 0.98), (0.42, 1.28), (0.6, 1.36), (0.86, 0.93), (0.9, 0.915), (1.0, 1.0)],
    "stop_loss": [(0.0, 1.22), (0.45, 1.34), (0.72, 1.16), (0.9, 1.05), (1.0, 1.0)],
    "downtrend": [(0.0, 1.62), (0.35, 1.45), (0.7, 1.2), (1.0, 1.0)],
    "overbought": [(0.0, 0.78), (0.6, 0.84), (0.88, 0.87), (1.0, 1.0)],
    "range": [(0.0, 1.0), (0.22, 1.07), (0.48, 0.95), (0.74, 1.05), (1.0, 1.0)],
    "deep_value": [(0.0, 1.55), (0.5, 1.3), (0.82, 1.04), (1.0, 1.0)],
}
_TAIL_VOL = {"uptrend": 0.011, "pullback_turning": 0.012, "stop_loss": 0.013, "downtrend": 0.014,
             "overbought": 0.008, "range": 0.011, "deep_value": 0.012}


def _anchor_date() -> datetime:
    return datetime.now(timezone.utc)


def _interp(knots: List[Tuple[float, float]], x: float) -> float:
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return knots[-1][1]


@lru_cache(maxsize=None)
def _canonical_values(symbol: str) -> Tuple[Tuple[float, float, float, float, int], ...]:
    """(open, high, low, close, volume) per day, oldest first.  Depends only on the symbol."""
    inst = INSTRUMENTS[symbol]
    rnd = random.Random(_seed_for("history", symbol, inst.salt))
    knots = _SHAPES[inst.scenario]
    head = DAYS - _TAIL

    # Older history: a random walk bridged so it ends exactly where the shaped final year starts.
    walk = [0.0]
    for _ in range(head - 1):
        walk.append(walk[-1] + rnd.gauss(0.0003, 0.016))
    start = math.log(knots[0][1])
    # Subtracting the walk's end point linearly pins its last value to 0, i.e. to `start` after the offset.
    log_levels = [w - walk[-1] * (i / (head - 1)) + start for i, w in enumerate(walk)]

    # Final year: the scenario shape plus bridged noise that is zero at both ends, tapered over the last
    # few days so the final moves follow the shape (that is what the setup indicators read).
    vol = _TAIL_VOL[inst.scenario]
    noise = [0.0]
    for _ in range(_TAIL - 1):
        noise.append(noise[-1] + rnd.gauss(0.0, vol))
    noise = [n - noise[-1] * (i / (_TAIL - 1)) for i, n in enumerate(noise)]
    taper_days = 3
    for i in range(_TAIL):
        x = i / (_TAIL - 1)
        remaining = _TAIL - 1 - i
        taper = min(1.0, remaining / taper_days)
        log_levels.append(math.log(_interp(knots, x)) + noise[i] * taper)

    closes = [math.exp(v) for v in log_levels]
    scale = inst.price / closes[-1]
    closes = [c * scale for c in closes]

    base_volume = max(150_000, int(inst.market_cap / inst.price / 180))
    rows = []
    prev = closes[0]
    for i, close in enumerate(closes):
        open_ = prev * (1 + rnd.gauss(0, 0.003))
        high = max(open_, close) * (1 + abs(rnd.gauss(0, 0.004)))
        low = min(open_, close) * (1 - abs(rnd.gauss(0, 0.004)))
        volume = base_volume * math.exp(rnd.gauss(0, 0.25))
        if inst.scenario == "pullback_turning" and i >= DAYS - 2:
            volume = base_volume * 1.9                # buyers stepping in on the turn: accumulation
        rows.append((round(open_, 2), round(high, 2), round(low, 2), round(close, 2), int(volume)))
        prev = close
    return tuple(rows)


def _canonical_frame(symbol: str) -> pd.DataFrame:
    rows = _canonical_values(symbol)
    end = _anchor_date().date()
    dates = pd.bdate_range(end=end, periods=len(rows))
    return pd.DataFrame(list(rows), columns=["Open", "High", "Low", "Close", "Volume"],
                        index=pd.DatetimeIndex(dates, name="Date"))


def _period_days(period: Optional[str]) -> int:
    period = (period or "1y").lower()
    if period == "ytd":
        today = _anchor_date().date()
        return max(1, len(pd.bdate_range(start=today.replace(month=1, day=1), end=today)))
    days = _PERIOD_DAYS.get(period)
    return days if days else 252


def price_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Daily OHLCV in yfinance's shape: the last N days of the instrument's canonical history.
    Empty for symbols outside the demo universe (yfinance's behaviour for an unknown ticker)."""
    symbol = str(symbol).upper()
    if symbol not in INSTRUMENTS:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    return _canonical_frame(symbol).iloc[-_period_days(period):].copy()


def latest_price(symbol: str) -> Optional[float]:
    symbol = str(symbol).upper()
    return float(_canonical_values(symbol)[-1][3]) if symbol in INSTRUMENTS else None


def ticker_info(symbol: str) -> Dict[str, Any]:
    symbol = str(symbol).upper()
    inst = INSTRUMENTS.get(symbol)
    if inst is None:
        return {}
    year = [row[3] for row in _canonical_values(symbol)[-252:]]
    f = inst.fundamentals

    def positive(value: float) -> Optional[float]:
        return value if value > 0 else None          # no P/E for a loss-maker, as yfinance reports it

    return {
        "longName": inst.name,
        "shortName": inst.name,
        "website": f"https://{symbol.lower()}.example",
        "sector": inst.sector,
        "industry": inst.industry,
        "marketCap": inst.market_cap,
        "trailingPE": positive(f["pe"]),
        "forwardPE": positive(f["fpe"]),
        "pegRatio": positive(f["peg"]),
        "priceToBook": f["pb"],
        "debtToEquity": f["de"],
        "returnOnEquity": f["roe"],
        "revenueGrowth": f["rg"],
        "earningsGrowth": f["eg"],
        "profitMargins": f["pm"],
        "currentPrice": year[-1],
        "fiftyTwoWeekLow": min(year),
        "fiftyTwoWeekHigh": max(year),
    }


def sec_financial_summary(symbol: str) -> Dict[str, Any]:
    symbol = str(symbol).upper()
    if symbol not in INSTRUMENTS:
        raise ValueError(f"{symbol} is not in the demo universe")
    rnd = random.Random(_seed_for("sec", symbol))
    today = _anchor_date().date()
    forms = rnd.sample(["10-K", "10-Q", "8-K", "DEF 14A"], k=3)
    dates = [(today - timedelta(days=30 * i + rnd.randint(1, 20))).isoformat() for i in range(len(forms))]
    return {
        "symbol": symbol,
        "cik": str(_seed_for("cik", symbol))[:10].zfill(10),
        "company_name": company_name(symbol),
        "recent_filings": {"form": forms, "filingDate": dates},
        "source": "demo_fixture",
    }


# --------------------------------------------------------------------------- headlines

_POSITIVE = [
    "{n} beats quarterly expectations as demand stays strong",
    "Analysts raise price target on {n} citing excellent margins",
    "{n} reports record revenue and a great quarter",
    "Investors cheer {n} after a successful product launch",
    "{n} posts impressive growth as new plant comes online",
    "{n} wins major contract, shares jump on strong outlook",
    "{n} raises dividend after excellent cash flow",
    "{n} shares rally on better than expected orders",
    "Upbeat analysts call {n} a strong pick",
    "{n} opens new hub to meet strong demand",
    "{n} delivers solid results and a bright outlook",
]
_NEGATIVE = [
    "{n} reports weak orders as customers delay spending",
    "{n} cuts outlook after weak demand and poor sales",
    "{n} faces lawsuit over failed product rollout",
    "Analysts downgrade {n} citing bad execution",
    "{n} shares slump after disappointing quarter",
    "{n} warns of difficult year ahead",
]
_NEUTRAL = [
    "{n} schedules quarterly earnings call",
    "{n} to present at industry conference next month",
    "{n} files annual report with regulators",
    "{n} announces board changes",
    "{n} names new chief financial officer",
    "{n} shares steady after broad market pullback",
    "{n} updates investors on capital plans",
    "{n} sets date for annual shareholder meeting",
    "{n} publishes sustainability report",
]
# Tone of every template above was measured with TextBlob (the scorer the app uses): positive > 0.1,
# negative < -0.1, neutral within [0, 0.12].  Keep that true when editing them.


def _news_plan(kind: str) -> List[Tuple[float, str]]:
    """(age in hours, tone bank) per headline for a news pattern."""
    if kind == "heating_up":     # a coverage surge in the last day, turning positive: the monitor's signal
        older = [(30 + 18 * i, "neutral") for i in range(9)]
        recent = [(1 + 2.5 * i, "positive") for i in range(8)]
        return recent + older
    if kind == "positive":
        return [(6 + 15 * i, "positive" if i % 3 else "neutral") for i in range(12)]
    if kind == "negative":
        recent = [(3 + 7 * i, "negative") for i in range(6)]
        older = [(60 + 20 * i, "neutral") for i in range(6)]
        return recent + older
    if kind == "quiet":
        return [(20 + 60 * i, "neutral") for i in range(4)]
    return [(5 + 14 * i, "neutral" if i % 4 else "positive") for i in range(12)]          # neutral


def _symbol_from_query(query: str) -> Optional[str]:
    """The collectors pass a search query such as '"Corvane Logistics" CRVN stock'; find the instrument."""
    import re
    for token in re.findall(r"[A-Za-z]{1,6}", str(query)):
        if token.upper() in INSTRUMENTS and token.isupper():
            return token.upper()
    lowered = str(query).lower()
    for inst in INSTRUMENTS.values():
        if inst.name.split()[0].lower() in lowered:
            return inst.symbol
    token = str(query).strip().upper()
    return token if token in INSTRUMENTS else None


def news_headlines(query: str, name: Optional[str] = None) -> List[Dict[str, Any]]:
    symbol = _symbol_from_query(query)
    if symbol is None:
        return []
    inst = INSTRUMENTS[symbol]
    short = " ".join(w for w in inst.name.split() if w not in ("Inc", "Corp", "Group"))
    banks = {"positive": _POSITIVE, "negative": _NEGATIVE, "neutral": _NEUTRAL}
    now = _anchor_date()
    out = []
    offset = _seed_for("headline", symbol)
    used = {"positive": 0, "negative": 0, "neutral": 0}
    for age_h, tone in _news_plan(inst.news):
        bank = banks[tone]
        # Walk each bank from a per-symbol starting point: no repeats until a bank is exhausted.
        title = bank[(offset + used[tone]) % len(bank)].format(n=short)
        used[tone] += 1
        out.append({
            "title": title,
            "link": None,                                  # synthetic: there is no article to open
            "published_at": (now - timedelta(hours=age_h)).isoformat(),
            "source": "Demo Wire · synthetic",
        })
    return out


# --------------------------------------------------------------------------- other collectors

def github_activity(company: str) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("github", company))
    return {
        "repositories_scanned": rnd.randint(5, 60),
        "organizations": [f"{company.lower().split()[0]}-oss"],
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


def patent_filings(company: str) -> Dict[str, Any]:
    rnd = random.Random(_seed_for("patents", company))
    total = rnd.randint(0, 120)
    return {
        "total_patents": total,
        "linux_related_patents": rnd.randint(0, max(1, total // 4)),
        "sample_size": min(total, 50),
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
    symbol = str(symbol).upper()
    inst = INSTRUMENTS.get(symbol)
    if inst is None or inst.sector in ("Financial Services", "Utilities"):
        return {"status": "not_applicable", "score": None, "reasons": ["no R&D line reported (synthetic filing)"],
                "sources": ["demo_fixture"]}
    rnd = random.Random(_seed_for("innovation", symbol))
    rd = {
        "fiscal_year_end": f"{_anchor_date().year - 1}-12-31",
        "rd_expense": rnd.randint(50_000_000, 4_000_000_000),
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
        "sources": ["demo_fixture"],
        "reasons": [f"R&D is {rd['rd_intensity_pct']:.1f}% of revenue",
                    f"R&D spending {rd['rd_growth_pct']:+.0f}% year over year"],
    }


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
        self.symbol = str(symbol).upper()

    @property
    def info(self) -> Dict[str, Any]:
        return ticker_info(self.symbol)

    @property
    def fast_info(self) -> _FastInfo:
        return _FastInfo({"lastPrice": latest_price(self.symbol)})

    @property
    def calendar(self) -> Dict[str, Any]:
        if self.symbol not in INSTRUMENTS:
            return {}
        rnd = random.Random(_seed_for("calendar", self.symbol))
        next_earnings = _anchor_date() + timedelta(days=rnd.randint(5, 80))
        return {"Earnings Date": [next_earnings.date()]}

    def history(self, period: str = "1y", **_kwargs: Any) -> pd.DataFrame:
        return price_history(self.symbol, period)


def _fake_download(symbols: Any, period: str = "1y", **_kwargs: Any) -> pd.DataFrame:
    if isinstance(symbols, str):
        symbols = symbols.split()
    frames = {str(sym).upper(): price_history(sym, period) for sym in symbols if is_demo_symbol(sym)}
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1)


def install_if_demo_mode() -> bool:
    """Enter demo mode for this process: isolation checks first, then the network guard and data shims.

    Runs from ``src/__init__.py`` before any other module in the package is imported, so it precedes
    every environment read, provider construction and network client in the codebase.
    """
    check_public_mode()          # 0) DEMO_PUBLIC without DEMO_MODE must not run the real app
    if not is_demo_mode():
        return False
    assert_isolated()            # 1) fail closed before anything can read a credential
    _disable_dotenv()            # 2) nothing may load a .env into this process later
    _no_temporary_files()        # 3) no library creates temporary files for the demo (it writes no files at all)
    install_network_guard()      # 4) last-resort, in-process: unexpected outbound calls fail loudly
    if not getattr(sys.modules.get("yfinance"), "__demo_fixture__", False):
        fake = types.ModuleType("yfinance")      # 5) synthetic market data; the real client is never imported
        fake.Ticker = _FakeTicker  # type: ignore[attr-defined]
        fake.download = _fake_download  # type: ignore[attr-defined]
        fake.__demo_fixture__ = True  # type: ignore[attr-defined]
        sys.modules["yfinance"] = fake
    return True
