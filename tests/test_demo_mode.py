"""
Regression tests for the public demo (DEMO_MODE=true).

Demo mode is decided when the `src` package is imported, so everything that needs the app *in* demo mode
runs in a fresh subprocess with a clean environment, and nothing leaks between these tests and the rest of
the suite, which runs in normal mode.  Pure fixture properties (determinism, slicing) are tested in-process.
Demo mode keeps all state in memory, so these tests never need (or touch) a cache folder.

One subprocess ("the probe") starts the real API over loopback HTTP exactly as start_demo.sh does (the API
builds the demo state itself at startup), exercises every endpoint and the real dashboard script (Streamlit
AppTest), records every filesystem mutation the process attempts, then reports what it saw as JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src import demo_data

REPO = Path(__file__).resolve().parent.parent
API_KEY = "test-demo-key"


def _clean_env(home: Path, **extra: str) -> dict:
    """A clean demo environment, as start_demo.sh builds it (env -i plus an allowlist)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "DEMO_MODE": "true",
        "API_KEY": API_KEY,
    }
    env.update(extra)
    return env


def _run(args: list, env: dict, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)


# ----------------------------------------------------------------------------- the probe

# Installed first, before anything from the app is imported: every Python-level filesystem mutation, and every
# database SQLite is asked to open, is recorded.  (C-level I/O is covered by the read-only sandbox check.)
AUDIT = r'''
import os, sys
FS_EVENTS, SQLITE_OPENS, PAUSED = [], [], []      # PAUSED: the test itself is staging files
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_MUTATING = {"os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate",
             "os.chmod", "os.chown", "os.utime", "shutil.rmtree", "shutil.copyfile", "shutil.move"}
def _audit(event, args):
    if PAUSED:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writes and not isinstance(path, int):
            FS_EVENTS.append(("open-for-write", os.fsdecode(path)))
    elif event in _MUTATING:
        FS_EVENTS.append((event, os.fsdecode(args[0]) if args and isinstance(args[0], (str, bytes, os.PathLike)) else repr(args[:1])))
    elif event == "sqlite3.connect":
        SQLITE_OPENS.append(str(args[0]))
sys.addaudithook(_audit)
'''

PROBE = AUDIT + r'''
import json, os, socket, sys, threading, time, http.server
import requests, uvicorn

from src import demo_data
from src.demo_data import INSTRUMENTS, DEMO_HOLDINGS, SCOUT_UNIVERSE

report = {"status": {}, "prices": {}}
H = {"X-API-Key": os.environ["API_KEY"]}

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

port = free_port()
server = uvicorn.Server(uvicorn.Config("backend.main:app", host="127.0.0.1", port=port, log_level="warning"))
threading.Thread(target=server.run, daemon=True).start()
for _ in range(2400):                               # startup builds the demo state before the API serves
    if server.started:
        break
    time.sleep(0.05)
assert server.started, "the API did not finish starting"
base = f"http://127.0.0.1:{port}"

def call(method, path, key=None, **kw):
    r = requests.request(method, base + path, headers=H, timeout=300, **kw)
    report["status"][key or f"{method} {path}"] = r.status_code
    try:
        return r.json()
    except ValueError:
        return None

# --- alerts left by the startup scan (built by the API before it started serving)
report["startup_alerts"] = [(a["meta"].get("symbol"), a["meta"].get("signal")) for a in call("GET", "/alerts")]

# --- every endpoint
report["health"] = call("GET", "/health")
report["unauthenticated_status"] = requests.get(base + "/portfolio", timeout=30).status_code
portfolio = call("GET", "/portfolio")
call("GET", "/portfolio/status")
review = call("GET", "/portfolio/review")
plan = call("GET", "/portfolio/plan")
scout = call("GET", "/scout?limit=10&max_market_cap=10000000000&min_off_high_pct=15", key="GET /scout")
shortlist = call("GET", "/monitor/shortlist")
wide = call("POST", "/monitor/wide-scan")
scan = call("POST", "/monitor/scan")
screener = call("GET", "/screener")
news = call("GET", "/news/CRVN")
call("GET", "/portfolio/suggest/CRVN")
call("GET", "/history/CRVN")
call("POST", "/decisions", json={"symbol": "CRVN", "action": "HOLD", "note": "probe"})
decisions = call("GET", "/decisions")
call("POST", "/watchlist", json={"symbol": "ALVQ"})
call("GET", "/watchlist")
call("GET", "/alert-rules")
chat_status = call("GET", "/chat/status")
call("POST", "/chat", key="POST /chat", json={"messages": [{"role": "user", "content": "hi"}]})
real = call("POST", "/analyze", key="POST /analyze real ticker", json={"symbol": "AAPL"})

report["review"] = {r["symbol"]: r["action"] for r in review["reviews"]}
report["review_adds"] = {r["symbol"]: {"shares": r["add_shares"], "dollars": r["add_dollars"]}
                         for r in review["reviews"]}
report["review_total"] = review["total_equity"]
report["plan"] = {"verdict": plan["verdict"], "eligible": plan["eligible"],
                  "allocations_now": [a["symbol"] for s in plan["scenarios"] if s["deposit"] == 0 for a in s["allocations"]]}
report["plan_allocations"] = {
    a["symbol"]: a["dollars"] for s in plan["scenarios"] if s["deposit"] == 0 for a in s["allocations"]
}
report["scout"] = {"universe_size": scout["universe_size"], "picks": [p["symbol"] for p in scout["picks"]]}
report["shortlist"] = [c["symbol"] for c in shortlist["candidates"]]
report["wide_scan_universe"] = wide["universe_size"]
report["scan_scanned"] = scan["scanned"]
report["screener_errors"] = screener["errors"]
report["news"] = {"status": news["status"], "trend": news["trend"], "source": news["source"],
                  "titles": [h["title"] for h in news["headlines"]],
                  "links": [h["link"] for h in news["headlines"]]}
report["decision_price"] = decisions["decisions"][0]["price"]
report["chat_status"] = chat_status
report["real_ticker"] = {"recommendation": real["recommendation"], "error": real.get("error")}

# --- prices: every endpoint and period must agree with the canonical series
import yfinance as yf
for sym in INSTRUMENTS:
    p = {"canonical": demo_data.latest_price(sym), "info": yf.Ticker(sym).info["currentPrice"],
         "fast_info": yf.Ticker(sym).fast_info.last_price}
    for period in ("5d", "1mo", "6mo", "1y", "2y", "5y", "10y"):
        p[f"history_{period}"] = float(yf.Ticker(sym).history(period=period)["Close"].iloc[-1])
    p["download_1y"] = float(yf.download([sym], period="1y")[sym]["Close"].iloc[-1])
    for period in ("1mo", "1y", "2y"):
        p[f"chart_{period}"] = call("GET", f"/chart/{sym}?period={period}", key=f"GET /chart/{period}")["close"][-1]
    report["prices"][sym] = p
for sym in list(INSTRUMENTS)[:8]:
    report["prices"][sym]["signal"] = call("GET", f"/signal/{sym}", key="GET /signal")["opportunity"]["latest_price"]
    analysis = call("POST", "/analyze", key="POST /analyze", json={"symbol": sym})
    report["prices"][sym]["analyze_current"] = analysis["financial_data"]["current_price"]
    report["prices"][sym]["analyze_setup"] = analysis["opportunity"]["latest_price"]
for sym, h in portfolio["holdings"].items():
    report["prices"][sym]["portfolio"] = float(h["price"])
for p in scout["picks"]:
    report["prices"][p["symbol"]]["scout"] = p["latest_price"]
for c in shortlist["candidates"]:
    report["prices"][c["symbol"]]["shortlist"] = c["price"]

# --- the dashboard itself (Streamlit AppTest), against the live demo API
os.environ["API_URL"] = base
PAUSED.append(1)                    # the test harness itself creates a temp dir on import: not app I/O
from streamlit.testing.v1 import AppTest
PAUSED.pop()
at = AppTest.from_file("src/dashboard.py", default_timeout=180)
at.run()
md = [m.value for m in at.markdown]
report["dashboard"] = {
    "exceptions": [str(e.value) for e in at.exception],
    "errors": [e.value for e in at.error],
    "banner": any("Demo · synthetic data" in m and "fictional" in m for m in md),
    "sidebar_tag": any("demo-tag" in m for m in md),
    "kpi_total": next((m for m in md if "Total value" in m and "kpi-value" in m), None),
    "chat_off": any("Chat is turned off in this demo" in m for m in md),
    "monitor_claim": any("scans every 30 minutes" in m for m in md),
    "review_cards": sum(1 for m in md if 'class="symbol"' in m and any(s in m for s in DEMO_HOLDINGS)),
    "captions": [c.value for c in at.caption],
}

# --- a demo dashboard pointed at a LIVE API must refuse to render
class Live(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "ok", "mode": "live"}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
live = http.server.HTTPServer(("127.0.0.1", 0), Live)
threading.Thread(target=live.serve_forever, daemon=True).start()
os.environ["API_URL"] = f"http://127.0.0.1:{live.server_address[1]}"
at2 = AppTest.from_file("src/dashboard.py", default_timeout=60)
at2.run()
report["mismatch"] = {"errors": [e.value for e in at2.error], "markdown": len(at2.markdown)}
live.shutdown()

# --- isolation of providers and background work
report["blocked_during_workflows"] = list(demo_data.BLOCKED_ATTEMPTS)
report["curl_cffi_loaded"] = "curl_cffi" in sys.modules
report["yfinance_is_fixture"] = bool(getattr(sys.modules["yfinance"], "__demo_fixture__", False))

import robin_stocks.robinhood as rh
import robin_stocks.robinhood.helper as rh_helper
from src import robinhood_reader
calls = []
rh.login = lambda *a, **k: calls.append("login")
robinhood_reader.request_get = lambda *a, **k: calls.append("request_get")
robinhood_reader.set_login_state = lambda *a, **k: calls.append("set_login_state")
session_file = os.path.join(os.environ["TEST_SCRATCH"], "fake_session.pickle")      # test harness file
open(session_file, "wb").write(b"not a real session")
reader = robinhood_reader.RobinhoodReader(username="u", password="p", interactive=True, session_path=session_file)
report["robinhood"] = {"logged_in": reader.logged_in, "calls": calls, "username": reader.username}

from src import chat_agent, monitor
try:
    chat_agent._post([{"role": "user", "content": "hi"}], {"base_url": "https://example.com", "api_key": "x", "model": "m"})
    report["chat_post"] = "sent"
except chat_agent.ChatError as exc:
    report["chat_post"] = str(exc)
os.environ["NTFY_URL"] = "https://ntfy.example.com/topic"          # set AFTER startup: must still be ignored
before = len(demo_data.BLOCKED_ATTEMPTS)
monitor.ntfy_notifier({"message": "m", "symbol": "CRVN", "signal": "STRONG"})
report["ntfy_attempts"] = len(demo_data.BLOCKED_ATTEMPTS) - before
del os.environ["NTFY_URL"]
try:
    monitor.run_forever()
    report["monitor"] = "ran"
except SystemExit as exc:
    report["monitor"] = str(exc)
try:
    import src.tasks.celery_app  # noqa: F401
    report["celery"] = "imported"
except RuntimeError as exc:
    report["celery"] = str(exc)
import dotenv
env_file = os.path.join(os.environ["TEST_SCRATCH"], ".env")                          # test harness file
open(env_file, "w").write("ROBINHOOD_PASSWORD=from-dotenv\n")
report["dotenv_loaded"] = dotenv.load_dotenv(env_file)
report["dotenv_leaked"] = "ROBINHOOD_PASSWORD" in os.environ

# --- the network guard itself (run last: these attempts are expected to be blocked)
guard = {}
for label, fn in {
    "dns": lambda: socket.getaddrinfo("example.com", 443),
    "connect_name": lambda: socket.create_connection(("example.com", 443), timeout=2),
    "connect_ip": lambda: socket.create_connection(("93.184.215.14", 443), timeout=2),
    "requests": lambda: requests.get("https://en.wikipedia.org/wiki/Main_Page", timeout=5),
}.items():
    try:
        fn()
        guard[label] = "allowed"
    except Exception as exc:
        # Only the guard's own refusal counts (a machine with no network at all must not pass this test).
        text = repr(exc) + " " + str(exc)
        guard[label] = "blocked" if isinstance(exc, demo_data.DemoNetworkBlocked) or "blocked by demo mode" in text else text
report["guard"] = guard
report["guard_recorded"] = list(demo_data.BLOCKED_ATTEMPTS)
report["loopback_ok"] = requests.get(base + "/health", timeout=10).ok

server.should_exit = True
scratch = os.environ["TEST_SCRATCH"]
report["fs_mutations"] = [e for e in FS_EVENTS if not e[1].startswith(scratch + os.sep)]
report["sqlite_opens"] = sorted(set(SQLITE_OPENS))
report["demo_state_keys"] = demo_data.demo_state_keys()
print("REPORT:" + json.dumps(report, default=str))
'''


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> dict:
    env = _clean_env(tmp_path_factory.mktemp("demo-home"), TEST_SCRATCH=str(tmp_path_factory.mktemp("scratch")))
    out = _run(["-c", PROBE], env, timeout=900)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("REPORT:")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    data = json.loads(lines[-1][len("REPORT:"):])
    data["probe_stdout"] = out.stdout
    data["probe_stderr"] = out.stderr
    return data


# ----------------------------------------------------------------------------- network isolation

def test_no_outbound_connection_is_attempted_by_any_workflow(probe):
    assert probe["blocked_during_workflows"] == []
    assert probe["curl_cffi_loaded"] is False            # the real market-data client is never imported
    assert probe["yfinance_is_fixture"] is True


def test_network_guard_blocks_external_hosts_and_allows_loopback(probe):
    assert probe["guard"] == {"dns": "blocked", "connect_name": "blocked", "connect_ip": "blocked", "requests": "blocked"}
    assert {"example.com", "93.184.215.14", "en.wikipedia.org"} <= set(probe["guard_recorded"])
    assert probe["loopback_ok"] is True


def test_every_endpoint_succeeds_offline(probe):
    failing = {k: v for k, v in probe["status"].items() if v != 200 and k != "POST /chat"}
    assert failing == {}
    assert probe["health"] == {"status": "ok", "mode": "demo", "public": False}
    assert probe["unauthenticated_status"] == 401         # the API key gate is unchanged in demo mode


def test_scout_and_shortlist_use_the_fictional_universe(probe):
    assert probe["scout"]["universe_size"] == len(demo_data.SCOUT_UNIVERSE) == 30
    assert len(probe["scout"]["picks"]) >= 5
    assert set(probe["scout"]["picks"]) <= set(demo_data.SCOUT_UNIVERSE)
    assert probe["shortlist"] and set(probe["shortlist"]) <= set(demo_data.SCOUT_UNIVERSE)
    assert probe["wide_scan_universe"] == 30
    assert probe["screener_errors"] == []


# ----------------------------------------------------------------------------- consistency

def test_every_price_view_agrees_with_the_canonical_series(probe):
    mismatches = {}
    for sym, views in probe["prices"].items():
        expected = views["canonical"]
        bad = {k: v for k, v in views.items() if v is None or abs(float(v) - expected) > 0.005}
        if bad:
            mismatches[sym] = (expected, bad)
    assert mismatches == {}
    # the seeded holdings were priced through the portfolio endpoint, the scout picks through the scanner
    assert all("portfolio" in probe["prices"][s] for s in demo_data.DEMO_HOLDINGS)
    assert sum(1 for v in probe["prices"].values() if "scout" in v) >= 5


def test_decision_log_records_the_canonical_price(probe):
    assert probe["decision_price"] == pytest.approx(demo_data.latest_price("CRVN"))


def test_portfolio_total_matches_holdings_at_canonical_prices(probe):
    seeded = demo_data.demo_portfolio()
    expected = seeded["cash"] + sum(h["quantity"] * demo_data.latest_price(h["symbol"]) for h in seeded["holdings"])
    assert probe["review_total"] == pytest.approx(expected, abs=0.01)


# ----------------------------------------------------------------------------- determinism (in-process)

def _digest() -> str:
    h = hashlib.sha256()
    for sym in demo_data.demo_symbols():
        for row in demo_data._canonical_values(sym):
            h.update(repr(row).encode())
    return h.hexdigest()


# Pinned so an accidental change to the generator (or to Python's random module) is caught.  If you change
# the fixtures on purpose, update this value in the same commit and re-check the demo screenshots.
GOLDEN_DIGEST = "eb1d8436204a135de79a47ec72fce9924717787af585c86792c3aed64198a998"


def test_fixture_generation_is_deterministic_across_processes(tmp_path):
    script = "from tests.test_demo_mode import _digest; print(_digest())"
    digests = set()
    for seed in ("1", "12345"):
        out = _run(["-c", script], {**_clean_env(tmp_path), "PYTHONHASHSEED": seed})
        assert out.returncode == 0, out.stderr
        digests.add(out.stdout.strip().splitlines()[-1])
    digests.add(_digest())                                # normal-mode process: same values
    assert digests == {GOLDEN_DIGEST}


def test_each_series_ends_exactly_at_its_specified_price():
    for sym, inst in demo_data.INSTRUMENTS.items():
        assert demo_data.latest_price(sym) == pytest.approx(inst.price, abs=0.005)


def test_periods_are_suffixes_of_one_canonical_history():
    for sym in ("CRVN", "VLMR", "ALVQ"):
        full = demo_data.price_history(sym, "10y")
        assert len(full) == demo_data.DAYS
        for period, days in (("5d", 5), ("1mo", 21), ("6mo", 126), ("1y", 252), ("2y", 504), ("5y", 1260)):
            part = demo_data.price_history(sym, period)
            assert len(part) == days
            assert part.equals(full.iloc[-days:])


def test_unknown_and_real_tickers_have_no_data(probe):
    assert demo_data.price_history("AAPL").empty and demo_data.ticker_info("NVDA") == {}
    assert demo_data.news_headlines('"Apple" AAPL stock') == []
    assert probe["real_ticker"]["recommendation"] == "ERROR"


def test_fictional_names_never_reuse_real_issuer_tickers_from_the_old_demo():
    assert not set(demo_data.INSTRUMENTS) & {"NVDA", "TSLA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "INTC", "IBM", "AMD"}


# ----------------------------------------------------------------------------- seeded workflows

def test_seeded_review_shows_add_hold_and_review(probe):
    assert probe["review"] == {"VLMR": "HOLD", "QNTX": "REVIEW", "HRBL": "ADD"}


def test_seeded_plan_has_money_to_put_to_work(probe):
    plan = probe["plan"]
    assert plan["verdict"] == "act_now"
    assert {"HRBL", "CRVN"} <= set(plan["eligible"])
    assert plan["allocations_now"]


def test_review_whole_shares_and_plan_fractional_allocation_stay_distinct(probe):
    review_add = probe["review_adds"]["HRBL"]
    plan_amount = probe["plan_allocations"]["HRBL"]
    price = demo_data.latest_price("HRBL")

    assert review_add["shares"] == int(review_add["dollars"] // price)
    assert review_add["dollars"] == pytest.approx(review_add["shares"] * price, abs=0.01)
    assert plan_amount > review_add["dollars"]
    assert plan_amount / price != pytest.approx(round(plan_amount / price), abs=1e-6)


def test_full_demo_workflow_writes_no_file_and_sqlite_opens_none(probe):
    """Startup, every endpoint and the real dashboard script, in one process: no Python-level file mutation at
    all, and SQLite was only ever asked to open an in-memory database."""
    assert probe["fs_mutations"] == []
    assert probe["sqlite_opens"] == [":memory:"]
    assert probe["demo_state_keys"] == ["manual_portfolio.json", "shortlist.json", "signals.json"]


def test_startup_scan_populates_the_signal_feed(probe):
    assert ("CRVN", "STRONG") in [tuple(a) for a in probe["startup_alerts"]]
    assert "[demo] state ready" in probe["probe_stdout"]


def test_news_is_synthetic_and_labelled(probe):
    assert probe["news"]["status"] == "ok" and probe["news"]["trend"] == "HEATING UP"
    assert all("Corvane Logistics" in t for t in probe["news"]["titles"])
    assert set(probe["news"]["links"]) == {None}
    assert probe["news"]["source"] == "demo (synthetic)"


def test_no_feed_repeats_a_headline():
    for sym in demo_data.demo_symbols():
        inst = demo_data.INSTRUMENTS[sym]
        titles = [h["title"] for h in demo_data.news_headlines(f'"{inst.name}" {sym} stock')]
        assert titles and len(titles) == len(set(titles)), sym


# ----------------------------------------------------------------------------- dashboard

def test_dashboard_initial_state_is_populated_and_labelled(probe):
    d = probe["dashboard"]
    assert d["exceptions"] == [] and d["errors"] == []
    assert d["banner"] and d["sidebar_tag"]
    seeded_total = f"{probe['review_total']:,.2f}"
    assert d["kpi_total"] and seeded_total in d["kpi_total"]      # populated without pressing Review
    assert d["review_cards"] >= 3
    assert d["chat_off"]
    assert not d["monitor_claim"]
    assert any("Background monitoring is off in this demo" in c for c in d["captions"])


def test_demo_dashboard_refuses_a_live_api(probe):
    errors = probe["mismatch"]["errors"]
    assert errors and "Refusing to show live data under demo labels" in errors[0]


# ----------------------------------------------------------------------------- credentials and providers

@pytest.mark.parametrize("name", demo_data.PRODUCTION_ENV_VARS)
def test_each_production_setting_is_refused(name):
    with pytest.raises(demo_data.DemoIsolationError) as exc:
        demo_data.assert_isolated({name: "super-secret-value"})
    assert name in str(exc.value) and "super-secret-value" not in str(exc.value)


def test_empty_production_settings_are_allowed():
    demo_data.assert_isolated({name: "" for name in demo_data.PRODUCTION_ENV_VARS})


@pytest.mark.parametrize("name", ["ROBINHOOD_PASSWORD", "DATABASE_URL"])
def test_demo_process_will_not_start_with_production_settings(tmp_path, name):
    out = _run(["-c", "import backend.main"], _clean_env(tmp_path, **{name: "super-secret-value"}))
    assert out.returncode != 0
    assert "DemoIsolationError" in out.stderr and name in out.stderr
    assert "super-secret-value" not in out.stderr + out.stdout


def test_robinhood_is_never_initialised(probe):
    assert probe["robinhood"] == {"logged_in": False, "calls": [], "username": None}


def test_hosted_llm_is_disabled(probe):
    assert probe["chat_status"]["configured"] is False and probe["chat_status"]["disabled"] == "demo"
    assert probe["status"]["POST /chat"] == 503
    assert "turned off in this public demo" in probe["chat_post"]


def test_background_monitoring_and_workers_are_disabled(probe):
    assert "not part of the demo" in probe["monitor"]
    assert "disabled in demo mode" in probe["celery"]
    assert probe["ntfy_attempts"] == 0


def test_dotenv_cannot_load_credentials_after_startup(probe):
    assert probe["dotenv_loaded"] is False and probe["dotenv_leaked"] is False


def test_demo_state_is_only_ever_seeded_in_demo_mode():
    import backend.main as api
    with pytest.raises(RuntimeError, match="demo mode only"):
        api.seed_demo_state()


@pytest.mark.parametrize("api_url", ["http://example.com", "http://93.184.215.14"])
def test_demo_rejects_non_loopback_api_url(tmp_path, api_url):
    out = _run(["-c", "import src"], _clean_env(tmp_path, API_URL=api_url))
    assert out.returncode != 0
    assert "API_URL must point to a loopback address" in out.stderr


def test_atomic_cache_write_replaces_destination_symlink_without_touching_target(tmp_path):
    target = tmp_path / "outside.txt"
    target.write_text("untouched")
    destination = tmp_path / "cache.txt"
    destination.symlink_to(target)

    demo_data.atomic_write_text(destination, "demo")              # full-app (non-demo) file behaviour

    assert destination.read_text() == "demo"
    assert not destination.is_symlink()
    assert target.read_text() == "untouched"


# ----------------------------------------------------------------------------- in-memory demo state
#
# Demo mode persists nothing to disk.  These tests prove it three ways: the storage functions in-process, the
# whole API (startup + every kind of state change) in a subprocess with a filesystem audit hook, and the three
# filesystem attacks from the previous review re-staged against temporary stand-ins.  None of them touches a
# real user directory, the real .cache_demo, or the original application.

def _snapshot(root: Path) -> dict:
    """Every entry under `root` with its type and exact content (symlinks by target), to prove nothing changed."""
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = ("link", os.readlink(p))
        elif p.is_file():
            st = p.stat()
            out[rel] = ("file", p.read_bytes(), oct(st.st_mode), st.st_nlink, st.st_mtime_ns)
        else:
            out[rel] = ("dir", oct(p.stat().st_mode))
    return out


def _fill(folder: Path, names) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text(f"REAL DATA: {name}")
    return folder


def _sqlite_decoy(path: Path) -> Path:
    """A stand-in for another application's real SQLite database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("create table real_portfolio(x)")
    conn.execute("insert into real_portfolio values ('real holding')")
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def demo_mode(monkeypatch):
    """Demo mode for in-process calls; the in-memory state is cleared afterwards."""
    monkeypatch.setenv("DEMO_MODE", "true")
    yield
    for key in demo_data.demo_state_keys():
        demo_data.remove_cache_file(demo_data.DEMO_STATE_ROOT / key)


def test_demo_state_lives_in_memory_and_creates_no_file(demo_mode, tmp_path, monkeypatch):
    from src import portfolio_source, signal_cache, wide_scan
    monkeypatch.chdir(tmp_path)
    root = demo_data.cache_root()

    portfolio_source.save_manual(cash=12.5, holdings=[{"symbol": "crvn", "quantity": 2}])
    signal_cache.save({"CRVN": {"opportunity": {"opportunity_score": 72}, "news": {"status": "ok"}}}, path=root / "signals.json")
    demo_data.atomic_write_bytes(root / "return_model.joblib", b"\x00model")

    assert portfolio_source.load_manual()["holdings"][0]["symbol"] == "CRVN"
    assert signal_cache.get("CRVN", path=root / "signals.json")[0]["opportunity_score"] == 72
    assert demo_data.read_cache_bytes(root / "return_model.joblib") == b"\x00model"
    assert wide_scan.load_shortlist(root / "shortlist.json") is None                 # nothing stored yet
    assert demo_data.cache_file_mtime(root / "signals.json") is not None
    demo_data.remove_cache_file(root / "signals.json")
    assert not demo_data.cache_file_exists(root / "signals.json")

    assert list(tmp_path.iterdir()) == []                         # nothing written next to the process
    assert root.parent == Path("/dev/null") and not os.path.lexists(root)           # no file can live there
    assert demo_data.demo_state_keys() == ["manual_portfolio.json", "return_model.joblib"]


def test_demo_mode_never_falls_back_to_real_storage(demo_mode, tmp_path):
    """Any path outside the in-memory state is refused (no fallback), before the filesystem is touched."""
    other_app_cache = _fill(tmp_path / "other_app" / ".cache", ("manual_portfolio.json", "signals.json"))
    before = _snapshot(tmp_path)
    targets = [other_app_cache / "manual_portfolio.json", other_app_cache / "signals.json",
               demo_data._REPO_ROOT / ".cache" / "signals.json", tmp_path / "new-file.json"]
    for target in targets:
        for operation in (lambda p: demo_data.atomic_write_text(p, "x"), demo_data.read_cache_text,
                          demo_data.cache_file_exists, demo_data.cache_file_mtime, demo_data.remove_cache_file):
            with pytest.raises(demo_data.DemoIsolationError, match="keeps its state in memory"):
                operation(target)
    assert _snapshot(tmp_path) == before and not (tmp_path / "new-file.json").exists()


# One subprocess = one API process: it starts the real API (whose startup builds the demo state), then changes
# every kind of state the demo can change.  Optional env vars stage the earlier filesystem attacks first.
WORKLOAD = AUDIT + r'''
import json, os, shutil, sys
from pathlib import Path
import src.demo_data as demo_data
fake_repo = os.environ.get("FAKE_REPO_ROOT")
if fake_repo:                       # the repository root (and its .cache_demo) is a temporary stand-in
    demo_data._REPO_ROOT = Path(fake_repo)
    legacy = Path(fake_repo) / ".cache_demo"
late_db = os.environ.get("LATE_DB_LINK")         # "symlink:<target>" or "hardlink:<target>", planted after import
from fastapi.testclient import TestClient
from backend.main import app
if late_db:
    PAUSED.append(1)
    kind, target = late_db.split(":", 1)
    (os.symlink if kind == "symlink" else os.link)(target, legacy / "stockhelpagent_demo.db")
    PAUSED.pop()
H = {"X-API-Key": os.environ["API_KEY"]}
out = {}
with TestClient(app) as c:                       # runs the API's startup: the demo state is built here
    def call(method, path, body=None):
        r = c.request(method, path, headers=H, json=body)
        assert r.status_code == 200, (method, path, r.status_code, r.text[:300])
        return r.json()
    out["alerts_at_start"] = sorted([a["meta"].get("symbol"), a["meta"].get("signal"), a["message"]] for a in call("GET", "/alerts"))
    pf = call("GET", "/portfolio")
    out["portfolio"] = {"cash": pf.get("cash"), "holdings": sorted(pf["holdings"])}
    out["review"] = {r["symbol"]: [r["action"], r["add_shares"], r["add_dollars"]] for r in call("GET", "/portfolio/review")["reviews"]}
    out["plan_now"] = [[a["symbol"], a["dollars"]] for s in call("GET", "/portfolio/plan")["scenarios"]
                       if s["deposit"] == 0 for a in s["allocations"]]
    out["shortlist"] = [x["symbol"] for x in call("GET", "/monitor/shortlist")["candidates"]]
    substitute = os.environ.get("SUBSTITUTE_LEGACY_CACHE")     # mid-run: the old cache path is swapped
    if substitute:
        PAUSED.append(1)
        impostor = Path(os.environ["IMPOSTOR"])
        os.rename(legacy, str(legacy) + "-moved")
        if substitute == "symlink":
            os.symlink(impostor, legacy)
        elif substitute == "directory":
            shutil.copytree(impostor, legacy)
        PAUSED.pop()
    # routine persistence: every kind of state a visitor can change
    call("PUT", "/portfolio/manual", {"cash": 1500.0, "holdings": [{"symbol": "VLMR", "quantity": 6, "average_buy_price": 96.1}]})
    call("POST", "/decisions", {"symbol": "CRVN", "action": "HOLD", "note": "workload"})
    call("POST", "/watchlist", {"symbol": "ALVQ"})
    call("POST", "/alert-rules", {"symbol": "CRVN", "kind": "price_below", "threshold": 50})
    call("POST", "/snooze", {"symbol": "QNTX", "days": 7})
    call("POST", "/monitor/scan")
    call("POST", "/monitor/wide-scan")
    out["decisions"] = [d["symbol"] for d in call("GET", "/decisions")["decisions"]]
    out["portfolio_after_edit"] = call("GET", "/portfolio").get("cash")
out["state_keys"] = demo_data.demo_state_keys()
out["fs_mutations"] = FS_EVENTS
out["sqlite_opens"] = sorted(set(SQLITE_OPENS))
print("WORKLOAD " + json.dumps(out, default=str))
'''


def _workload(tmp_path: Path, **extra: str) -> dict:
    out = _run(["-c", WORKLOAD], _clean_env(tmp_path / "home", **extra), timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("WORKLOAD ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    result = json.loads(lines[-1][len("WORKLOAD "):])
    assert result["fs_mutations"] == [], result["fs_mutations"]   # the API wrote no file, anywhere
    assert result["sqlite_opens"] == [":memory:"]                 # SQLite never opened a file
    return result


@pytest.fixture
def stand_ins(tmp_path):
    """A stand-in repository with a legacy .cache_demo holding real-looking data, and another app's database."""
    (tmp_path / "home").mkdir()
    repo = tmp_path / "fake-demo-repo"
    (repo / ".git").mkdir(parents=True)
    legacy = _fill(repo / ".cache_demo", ("manual_portfolio.json", "signals.json", "shortlist.json", "theme.txt"))
    decoy = _sqlite_decoy(tmp_path / "other_app" / "real_app.db")
    return repo, legacy, decoy


def test_copilot_finding_1_hardlinked_database_in_a_legacy_cache_is_never_touched(tmp_path, stand_ins):
    """Finding 1: the legacy cache's demo database is a hardlink to another app's SQLite database."""
    repo, legacy, decoy = stand_ins
    os.link(decoy, legacy / "stockhelpagent_demo.db")
    (legacy / "return_model.joblib").symlink_to(tmp_path / "other_app" / "real_app.db")
    before = _snapshot(tmp_path / "other_app"), _snapshot(legacy)

    result = _workload(tmp_path, FAKE_REPO_ROOT=str(repo))

    assert (_snapshot(tmp_path / "other_app"), _snapshot(legacy)) == before          # byte-identical, same links
    assert sorted(h for h in result["portfolio"]["holdings"]) == sorted(demo_data.DEMO_HOLDINGS)   # fixtures, not legacy data


@pytest.mark.parametrize("swap", ["symlink", "directory", "removed"])
def test_copilot_finding_2_a_substituted_cache_directory_receives_nothing(tmp_path, stand_ins, swap):
    """Finding 2: while the demo runs, its (former) cache path is renamed and replaced; routine persistence
    continues.  Nothing may be written to the impostor, the moved folder, or a recreated path."""
    repo, legacy, _ = stand_ins
    impostor = _fill(tmp_path / "impostor", ("manual_portfolio.json", "signals.json", "stockhelpagent_demo.db"))
    before = _snapshot(tmp_path / "impostor"), _snapshot(legacy)

    result = _workload(tmp_path, FAKE_REPO_ROOT=str(repo), SUBSTITUTE_LEGACY_CACHE=swap, IMPOSTOR=str(impostor))

    assert result["decisions"] == ["CRVN"] and float(result["portfolio_after_edit"]) == 1500.0   # persistence worked
    assert _snapshot(tmp_path / "impostor") == before[0]
    assert _snapshot(Path(str(legacy) + "-moved")) == before[1]
    if swap == "symlink":
        assert os.readlink(legacy) == str(impostor)
    elif swap == "directory":
        assert {k: v[:2] for k, v in _snapshot(legacy).items()} == {k: v[:2] for k, v in before[0].items()}
    else:
        assert not os.path.lexists(legacy)                        # nothing recreated the path


@pytest.mark.parametrize("link", ["symlink_to_existing_database", "symlink_to_nonexistent_file",
                                  "hardlink_to_existing_database"])
def test_copilot_finding_3_sqlite_creates_and_modifies_no_file(tmp_path, stand_ins, link):
    """Finding 3: a database link planted after import used to make SQLite open (or create) the target."""
    repo, legacy, decoy = stand_ins
    target = tmp_path / "other_app" / "never-created.db" if link == "symlink_to_nonexistent_file" else decoy
    before = _snapshot(tmp_path / "other_app")

    _workload(tmp_path, FAKE_REPO_ROOT=str(repo), LATE_DB_LINK=f"{link.split('_')[0]}:{target}")

    after = _snapshot(tmp_path / "other_app")
    if link == "hardlink_to_existing_database":                   # the attack's own link adds one to the count
        assert after["real_app.db"][3] == before["real_app.db"][3] + 1
        after = {k: v[:3] + v[4:] for k, v in after.items()}
        before = {k: v[:3] + v[4:] for k, v in before.items()}
    assert after == before                                        # byte-identical, same mtime; no new file
    assert not (tmp_path / "other_app" / "never-created.db").exists()


def test_restarting_the_api_recreates_the_same_demo_state(tmp_path):
    (tmp_path / "home").mkdir()
    first, second = _workload(tmp_path), _workload(tmp_path)
    for key in ("alerts_at_start", "portfolio", "review", "plan_now", "shortlist"):
        assert first[key] == second[key], key
    assert first["alerts_at_start"] and first["review"] == {"VLMR": ["HOLD", 0, 0.0], "QNTX": ["REVIEW", 0, 0.0],
                                                             "HRBL": ["ADD", 1, 27.35]}
    assert first["state_keys"] == ["manual_portfolio.json", "shortlist.json", "signals.json"]


# ----------------------------------------------------------------------------- readiness and concurrency

STARTUP = r'''
import json, os, socket, sys, threading, time
import requests, uvicorn
import backend.main as api
if os.environ.get("FAIL_STARTUP_SCAN"):
    def broken_scan(db):
        raise RuntimeError("simulated failure while building the demo state")
    api.monitor_scan = broken_scan
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="error"))
thread = threading.Thread(target=server.run, daemon=True); thread.start()
H, base, report = {"X-API-Key": os.environ["API_KEY"]}, f"http://127.0.0.1:{port}", {"health_polls_refused": 0}
deadline = time.time() + 120
while time.time() < deadline:
    try:
        health = requests.get(base + "/health", timeout=2)
    except requests.ConnectionError:
        report["health_polls_refused"] += 1
        if not thread.is_alive():
            break
        time.sleep(0.05)
        continue
    # The first moment /health answers, everything must already be in place.
    report["health"] = health.json()
    report["alerts"] = len(requests.get(base + "/alerts", headers=H, timeout=30).json())
    report["holdings"] = sorted(requests.get(base + "/portfolio", headers=H, timeout=30).json()["holdings"])
    report["shortlist"] = len(requests.get(base + "/monitor/shortlist", headers=H, timeout=30).json()["candidates"])
    first = api.seed_demo_state()
    report["seed_again_is_same"] = api.seed_demo_state() is first
    report["alerts_after_seeding_again"] = len(requests.get(base + "/alerts", headers=H, timeout=30).json())
    break
report["server_started"] = bool(server.started)
report["thread_alive"] = thread.is_alive()
server.should_exit = True
print("STARTUP " + json.dumps(report))
'''


def _startup(tmp_path: Path, **extra: str) -> tuple:
    out = _run(["-c", STARTUP], _clean_env(tmp_path, **extra), timeout=300)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("STARTUP ")]
    assert lines, out.stdout[-3000:] + out.stderr[-6000:]
    return json.loads(lines[-1][len("STARTUP "):]), out


def test_api_reports_healthy_only_after_the_demo_state_is_complete(tmp_path):
    report, _ = _startup(tmp_path)
    assert report["server_started"] and report["health"] == {"status": "ok", "mode": "demo", "public": False}
    assert report["alerts"] >= 1 and report["holdings"] == sorted(demo_data.DEMO_HOLDINGS) and report["shortlist"] > 0
    assert report["seed_again_is_same"] and report["alerts_after_seeding_again"] == report["alerts"]   # idempotent


def test_api_never_reports_healthy_when_the_demo_state_cannot_be_built(tmp_path):
    report, out = _startup(tmp_path, FAIL_STARTUP_SCAN="1")
    assert "health" not in report and not report["server_started"] and not report["thread_alive"]
    assert report["health_polls_refused"] >= 1
    assert "simulated failure while building the demo state" in out.stdout + out.stderr


CONCURRENCY = r'''
import json, os, socket, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests, uvicorn
from src.db import database
from src.db.models import DecisionRecord
report = {}

# (1) Overlapping transactions: A writes without committing and holds on; B commits meanwhile; A rolls back.
database.init_db()
a_writing, events = threading.Event(), []
def session_a():
    s = database.SessionLocal()
    s.add(DecisionRecord(symbol="AAA", action="HOLD", note="A: rolled back")); s.flush()
    a_writing.set(); time.sleep(0.6); events.append("A rolling back"); s.rollback(); s.close()
def session_b():
    a_writing.wait(); started = time.time()
    s = database.SessionLocal()
    s.add(DecisionRecord(symbol="BBB", action="HOLD", note="B: committed")); s.commit(); s.close()
    events.append("B committed"); report["b_waited_s"] = round(time.time() - started, 2)
threads = [threading.Thread(target=session_a), threading.Thread(target=session_b)]
[t.start() for t in threads]; [t.join() for t in threads]
with database.SessionLocal() as s:
    report["after_overlap"] = sorted(r.note for r in s.query(DecisionRecord).all())
report["overlap_order"] = events

# (2) Many threads, each committing or rolling back its own work.
def worker(i):
    with database.SessionLocal() as s:
        s.add(DecisionRecord(symbol=f"T{i % 7}", action="HOLD", note=f"stress {i}"))
        if i % 5 == 0:
            s.rollback(); return 0
        s.commit(); return 1
with ThreadPoolExecutor(16) as pool:
    committed = sum(pool.map(worker, range(400)))
with database.SessionLocal() as s:
    report["stress_committed"], report["stress_rows"] = committed, s.query(DecisionRecord).filter(DecisionRecord.note.like("stress %")).count()

# (3) Overlapping HTTP requests against the real API (single process), including two slow scans.
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config("backend.main:app", host="127.0.0.1", port=port, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.05)
base, H = f"http://127.0.0.1:{port}", {"X-API-Key": os.environ["API_KEY"]}
def http_rows():                    # counted in the shared in-memory database (the listing endpoint caps at 200)
    with database.SessionLocal() as s:
        return s.query(DecisionRecord).filter(DecisionRecord.note.like("http %")).count()
def request(i):
    kind = i % 6
    if kind in (0, 1, 2):
        return requests.post(base + "/decisions", headers=H, json={"symbol": "CRVN", "action": "HOLD", "note": f"http {i}"}, timeout=180).status_code
    if kind == 3:
        return requests.get(base + "/decisions", headers=H, timeout=180).status_code
    if kind == 4:
        return requests.get(base + "/portfolio/review", headers=H, timeout=180).status_code
    return requests.get(base + "/alerts", headers=H, timeout=180).status_code
with ThreadPoolExecutor(12) as pool:
    scans = [pool.submit(lambda: requests.post(base + "/monitor/scan", headers=H, timeout=180).status_code) for _ in range(2)]
    codes = list(pool.map(request, range(120))) + [f.result() for f in scans]
report["http_status_counts"] = {str(c): codes.count(c) for c in set(codes)}
report["http_decisions_added"] = http_rows()
report["http_decisions_expected"] = sum(1 for i in range(120) if i % 6 in (0, 1, 2))
server.should_exit = True
print("CONCURRENCY " + json.dumps(report))
'''


def test_in_memory_database_serializes_overlapping_sessions_and_requests(tmp_path):
    out = _run(["-c", CONCURRENCY], _clean_env(tmp_path), timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("CONCURRENCY ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    r = json.loads(lines[-1][len("CONCURRENCY "):])
    assert r["after_overlap"] == ["B: committed"]                 # A's rollback did not undo B; B did not commit A
    assert r["overlap_order"] == ["A rolling back", "B committed"] and r["b_waited_s"] >= 0.4   # B queued for A
    assert r["stress_rows"] == r["stress_committed"] == 320
    assert r["http_status_counts"] == {"200": 122}
    assert r["http_decisions_added"] == r["http_decisions_expected"] == 60


# ----------------------------------------------------------------------------- API_URL validation (L2)

@pytest.mark.parametrize("api_url", [
    "10.99.0.1:9555", "127.0.0.1:8011", "localhost:8011",            # scheme-less (the review's case)
    "//127.0.0.1:8011", "ftp://127.0.0.1/", "file:///etc/passwd", "http://", "http:///path",
    "http://user:pw@127.0.0.1:8011", " http://127.0.0.1:8011", "http://127.0.0.1:8011 ",
    "http://127.0.0.1:8011\n", "http://127.0.0.1:99999", "http://127.0.0.1:port", "http://[::1",
    "http://127.0.0.1:8011\\@10.99.0.1:9555",
])
def test_demo_rejects_malformed_api_url(monkeypatch, api_url):
    monkeypatch.setenv("API_URL", api_url)
    with pytest.raises(demo_data.DemoIsolationError, match="API_URL is malformed"):
        demo_data._allowed_extra_hosts()


@pytest.mark.parametrize("api_url", ["http://example.com:8011", "http://10.99.0.1:9555", "http://[fd00::1]:8011",
                                     "http://[::ffff:10.99.0.1]:8011", "http://0x7f000001:8011"])
def test_demo_rejects_well_formed_non_loopback_api_url(monkeypatch, api_url):
    monkeypatch.setenv("API_URL", api_url)
    with pytest.raises(demo_data.DemoIsolationError, match="must point to a loopback address"):
        demo_data._allowed_extra_hosts()


@pytest.mark.parametrize("api_url, host", [("http://localhost:8011", "localhost"), ("http://127.0.0.1:8011", "127.0.0.1"),
                                           ("https://127.0.0.1", "127.0.0.1"), ("http://[::1]:8011/", "::1"),
                                           ("HTTP://LOCALHOST:8011", "localhost")])
def test_demo_accepts_loopback_api_url(monkeypatch, api_url, host):
    monkeypatch.setenv("API_URL", api_url)
    assert demo_data._allowed_extra_hosts() == {host}


def test_demo_process_refuses_to_start_with_a_scheme_less_api_url(tmp_path):
    out = _run(["-c", "import src"], _clean_env(tmp_path, API_URL="10.99.0.1:9555"))
    assert out.returncode != 0 and "API_URL is malformed" in out.stderr
    assert "10.99.0.1" not in out.stderr                            # the value is never echoed


# ----------------------------------------------------------------------------- theme persistence (L4)

@pytest.fixture
def dashboard():
    from src import dashboard as module
    return module


def test_theme_storage_failure_is_reported_not_raised(dashboard, tmp_path, monkeypatch, capsys):
    def disk_full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(dashboard, "THEME_FILE", str(tmp_path / "theme.txt"))
    monkeypatch.setattr(dashboard, "atomic_write_text", disk_full)

    dashboard.save_theme("sumi")                                    # must not raise

    assert "theme choice not saved" in capsys.readouterr().err


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions")
def test_theme_on_a_read_only_directory_is_reported_not_raised(dashboard, tmp_path, monkeypatch, capsys):
    read_only = tmp_path / "ro"
    read_only.mkdir()
    read_only.chmod(0o500)
    monkeypatch.setattr(dashboard, "THEME_FILE", str(read_only / "theme.txt"))
    try:
        dashboard.save_theme("sumi")
    finally:
        read_only.chmod(0o700)
    assert "PermissionError" in capsys.readouterr().err and not (read_only / "theme.txt").exists()


def test_demo_theme_is_session_only_and_never_touches_a_file(dashboard, tmp_path, monkeypatch):
    planted = tmp_path / "theme.txt"
    planted.write_text("arcade")                                  # a theme file the demo must neither read nor write
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setattr(dashboard, "THEME_FILE", str(planted))
    monkeypatch.setattr(dashboard, "atomic_write_text", lambda *_a: pytest.fail("demo mode wrote a theme file"))

    dashboard.save_theme("sumi")

    assert dashboard.load_saved_theme() is None                    # the choice lives in the session and ?theme=
    assert planted.read_text() == "arcade" and sorted(os.listdir(tmp_path)) == ["theme.txt"]


# ----------------------------------------------------------------------------- read-only public mode (DEMO_PUBLIC)
#
# DEMO_PUBLIC=true is the variant for public hosting: visitors explore and calculate, nothing they do changes the
# state other visitors see.  One script runs in both modes: in public mode it inventories every route, tries
# alternate spellings, bypasses the request gate to prove the state itself refuses changes, and compares the whole
# state (in-memory store and database dump) before and after; in local mode it shows nothing changed for the
# interactive demo.  Both runs report the same calculations, which must be identical.

PUBLIC_WORKLOAD = AUDIT + r'''
import json, os, sys
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
import backend.main as api
from backend.schemas import DecisionCreate
from src import demo_data, portfolio_source, signal_cache
from src.db.database import SessionLocal, _demo_database_connection
from src.db.models import DecisionRecord

PUBLIC = demo_data.is_public_mode()
H = {"X-API-Key": os.environ["API_KEY"]}
PATH_SAMPLES = {"symbol": "CRVN", "rule_id": "1"}
BODIES = {"/analyze": {"symbol": "CRVN"}, "/portfolio/manual": {"cash": 1.0, "holdings": []},
          "/decisions": {"symbol": "CRVN", "action": "HOLD"}, "/watchlist": {"symbol": "ALVQ"},
          "/alert-rules": {"symbol": "CRVN", "kind": "price_below", "threshold": 5},
          "/snooze": {"symbol": "QNTX", "days": 7}, "/chat": {"messages": [{"role": "user", "content": "hi"}]}}

def state():
    return {"store": {k: demo_data.read_cache_text(demo_data.DEMO_STATE_ROOT / k) for k in demo_data.demo_state_keys()},
            "db": list(_demo_database_connection().iterdump())}

out = {"public": PUBLIC}
with TestClient(api.app) as c:
    def get(path, **kw):
        r = c.get(path, headers=H, **kw); assert r.status_code == 200, (path, r.status_code, r.text[:300]); return r.json()
    def post(path, body):
        r = c.post(path, headers=H, json=body); assert r.status_code == 200, (path, r.status_code, r.text[:300]); return r.json()
    out["health"] = c.get("/health").json()
    before = state()

    # 1) the calculations a visitor can run (must be identical in both modes)
    a = post("/analyze", {"symbol": "CRVN"})
    plan = get("/portfolio/plan", params={"deposit": 250})
    out["calc"] = {
        "analyze": {k: v for k, v in a.items() if k != "data_as_of"},       # the whole analysis but its timestamp
        "review": {r["symbol"]: [r["action"], r["add_shares"], r["add_dollars"]] for r in get("/portfolio/review")["reviews"]},
        "plan_250": [[s["deposit"], [[x["symbol"], x["dollars"]] for x in s["allocations"]]] for s in plan["scenarios"]],
        "suggest": get("/portfolio/suggest/HRBL")["suggestion"],
        "scout": [get("/scout", params=p) for p in ({"limit": 5}, {"limit": 3, "max_market_cap": 2e9, "min_off_high_pct": 25},
                                                     {"limit": 30, "max_market_cap": 5e10, "min_off_high_pct": 5},
                                                     {"limit": 10, "max_market_cap": 1e9, "min_off_high_pct": 40})],
        "chart_tail": get("/chart/CRVN", params={"period": "1y"})["close"][-5:],
        "signal": get("/signal/CRVN")["opportunity"]["opportunity_score"],
        "screener": get("/screener", params={"symbols": "CRVN,LMTH"})["ranked"],
        "news": get("/news/CRVN")["headline_count"],
    }
    out["history_after_analyze"] = len(get("/history/CRVN"))

    # 2) inventory: every method of every route the API has
    inventory = {}
    for route in api.app.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in sorted(route.methods):
            path = route.path.format(**PATH_SAMPLES)
            r = c.request(method, path, headers=H, json=BODIES.get(route.path))
            inventory[f"{method} {route.path}"] = r.status_code
    out["inventory"] = inventory

    if PUBLIC:
        # 3) alternate spellings and methods of state-changing requests
        attempts = {
            "PUT //portfolio/manual": c.put("//portfolio/manual", headers=H, json=BODIES["/portfolio/manual"]),
            "PUT /portfolio/manual/": c.put("/portfolio/manual/", headers=H, json=BODIES["/portfolio/manual"]),
            "PUT /portfolio/%6danual": c.put("/portfolio/%6danual", headers=H, json=BODIES["/portfolio/manual"]),
            "PUT /PORTFOLIO/MANUAL": c.put("/PORTFOLIO/MANUAL", headers=H, json=BODIES["/portfolio/manual"]),
            "POST /monitor/scan?x=1": c.post("/monitor/scan?x=1", headers=H),
            "POST /monitor/./scan": c.post("/monitor/./scan", headers=H),
            "POST /decisions + override header": c.post("/decisions", headers={**H, "X-HTTP-Method-Override": "GET"},
                                                        json=BODIES["/decisions"]),
            "GET /decisions + override header PUT": c.get("/decisions", headers={**H, "X-HTTP-Method-Override": "DELETE"}),
            "PATCH /watchlist": c.patch("/watchlist", headers=H, json=BODIES["/watchlist"]),
            "OPTIONS /analyze": c.options("/analyze", headers=H),
            "HEAD /alerts": c.head("/alerts", headers=H),
            "GET /docs": c.get("/docs"), "GET /openapi.json": c.get("/openapi.json"), "GET /redoc": c.get("/redoc"),
            "GET /chart/AAPL (real ticker)": c.get("/chart/AAPL", headers=H),
            "POST /analyze AAPL": c.post("/analyze", headers=H, json={"symbol": "AAPL"}),
            "POST /analyze not JSON": c.post("/analyze", headers={**H, "content-type": "application/json"}, content=b"{"),
            "POST /analyze 9 KB": c.post("/analyze", headers={**H, "content-type": "application/json"},
                                         content=b'{"symbol":"CRVN","pad":"' + b"x" * 9000 + b'"}'),
            "POST /analyze 9 KB chunked": c.post("/analyze", headers={**H, "content-type": "application/json"},
                                                 content=(b"x" * 1024 for _ in range(9))),
            "GET /screener 41 symbols": c.get("/screener", headers=H, params={"symbols": ",".join(["CRVN"] * 41)}),
            "GET /screener unknown": c.get("/screener", headers=H, params={"symbols": "CRVN,AAPL"}),
            "GET /scout limit 51": c.get("/scout", headers=H, params={"limit": 51}),
            "GET /scout limit nan": c.get("/scout", headers=H, params={"limit": "lots"}),
            "GET /portfolio/plan deposit 1e7": c.get("/portfolio/plan", headers=H, params={"deposit": 1e7}),
            "GET /portfolio/plan deposit -1": c.get("/portfolio/plan", headers=H, params={"deposit": -1}),
            "GET /chart period 99y": c.get("/chart/CRVN", headers=H, params={"period": "99y"}),
            "GET /decisions symbol unknown": c.get("/decisions", headers=H, params={"symbol": "AAPL"}),
            "GET /alerts 2 KB query": c.get("/alerts?" + "a=" + "b" * 2048, headers=H),
        }
        out["attempts"] = {k: r.status_code for k, r in attempts.items()}
        out["read_only_message"] = attempts["PATCH /watchlist"].json()["detail"]

        # 4) the second lock: code that bypasses the gate still cannot change the state
        direct = {}
        def attempt(label, fn):
            try:
                fn(); direct[label] = "CHANGED"
            except Exception as exc:
                direct[label] = f"{type(exc).__name__}: {exc}"[:160]
        def orm_insert():
            db = SessionLocal()
            try:
                db.add(DecisionRecord(symbol="CRVN", action="HOLD")); db.commit()
            finally:
                db.close()
        attempt("store: save portfolio", lambda: portfolio_source.save_manual(cash=1.0, holdings=[]))
        attempt("store: save signals", lambda: signal_cache.save({}))
        attempt("store: remove a key", lambda: demo_data.remove_cache_file(demo_data.DEMO_STATE_ROOT / "signals.json"))
        attempt("database: ORM insert", orm_insert)
        attempt("database: raw DELETE", lambda: _demo_database_connection().execute("DELETE FROM alerts"))
        attempt("database: raw CREATE", lambda: _demo_database_connection().execute("CREATE TABLE x (y)"))
        def with_session(fn):
            def run():
                with SessionLocal() as db:                  # returns the single connection to the pool afterwards
                    return fn(db)
            return run
        attempt("endpoint called directly", with_session(lambda db: api.log_decision(DecisionCreate(symbol="CRVN", action="HOLD"), db)))
        attempt("startup scan called directly", with_session(api.monitor_scan))
        out["direct"] = direct
    after = state()
    out["state_unchanged"] = after == before
    out["state_keys"] = sorted(before["store"])
    out["db_rows"] = len(before["db"])
out["fs_mutations"] = FS_EVENTS
out["sqlite_opens"] = sorted(set(SQLITE_OPENS))
print("PUBLIC " + json.dumps(out, default=str))
'''

PUBLIC_ALLOWED = {"GET /health", "GET /portfolio", "GET /portfolio/status", "GET /alerts", "GET /decisions",
                  "GET /watchlist", "GET /alert-rules", "GET /monitor/shortlist", "GET /chat/status",
                  "GET /history/{symbol}", "GET /chart/{symbol}", "GET /news/{symbol}", "POST /analyze",
                  "GET /portfolio/review", "GET /portfolio/plan", "GET /portfolio/suggest/{symbol}",
                  "GET /signal/{symbol}", "GET /screener", "GET /scout"}
PUBLIC_REFUSED = {"PUT /portfolio/manual", "POST /monitor/scan", "POST /monitor/wide-scan", "POST /decisions",
                  "POST /watchlist", "DELETE /watchlist/{symbol}", "POST /alert-rules", "DELETE /alert-rules/{rule_id}",
                  "POST /snooze", "POST /chat"}


def _public_workload(tmp_path: Path, public: bool) -> dict:
    extra = {"DEMO_PUBLIC": "true"} if public else {}
    out = _run(["-c", PUBLIC_WORKLOAD], _clean_env(tmp_path / ("public" if public else "local"), **extra), timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("PUBLIC ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    result = json.loads(lines[-1][len("PUBLIC "):])
    assert result["public"] is public
    assert result["fs_mutations"] == [] and result["sqlite_opens"] == [":memory:"]     # no file, either mode
    return result


@pytest.fixture(scope="module")
def public_and_local(tmp_path_factory) -> tuple:
    root = tmp_path_factory.mktemp("public-mode")
    for sub in ("public", "local"):
        (root / sub).mkdir()
    return _public_workload(root, public=True), _public_workload(root, public=False)


def test_every_api_route_is_classified_for_the_public_demo(public_and_local):
    """A route added later without a decision about the public demo fails here (the gate refuses it by default)."""
    public, _ = public_and_local
    assert set(public["inventory"]) == PUBLIC_ALLOWED | PUBLIC_REFUSED
    import backend.main as api
    assert {f"{m} {p}" for m, p in api.PUBLIC_ROUTES} == PUBLIC_ALLOWED


def test_public_demo_refuses_every_state_change_and_serves_every_read(public_and_local):
    public, _ = public_and_local
    assert {k: v for k, v in public["inventory"].items() if k in PUBLIC_REFUSED} == {k: 403 for k in PUBLIC_REFUSED}
    assert {k: v for k, v in public["inventory"].items() if k in PUBLIC_ALLOWED} == {k: 200 for k in PUBLIC_ALLOWED}
    assert "read-only public demo" in public["read_only_message"] and "./start_demo.sh" in public["read_only_message"]
    assert public["health"] == {"status": "ok", "mode": "demo", "public": True}


def test_public_demo_state_is_byte_identical_after_every_kind_of_request(public_and_local):
    public, _ = public_and_local
    assert public["state_unchanged"] is True                      # in-memory store and full database dump
    assert public["history_after_analyze"] == 0                   # an analysis is a calculation, not a record
    assert public["state_keys"] == ["manual_portfolio.json", "shortlist.json", "signals.json"] and public["db_rows"] > 0


def test_alternate_paths_methods_and_inputs_cannot_bypass_the_public_gate(public_and_local):
    attempts = public_and_local[0]["attempts"]
    assert attempts == {
        "PUT //portfolio/manual": 404, "PUT /portfolio/manual/": 404, "PUT /portfolio/%6danual": 403,
        "PUT /PORTFOLIO/MANUAL": 404, "POST /monitor/scan?x=1": 403, "POST /monitor/./scan": 403,
        "POST /decisions + override header": 403, "GET /decisions + override header PUT": 200,
        "PATCH /watchlist": 403, "OPTIONS /analyze": 403, "HEAD /alerts": 403,
        "GET /docs": 404, "GET /openapi.json": 404, "GET /redoc": 404,
        "GET /chart/AAPL (real ticker)": 404, "POST /analyze AAPL": 404, "POST /analyze not JSON": 422,
        "POST /analyze 9 KB": 413, "POST /analyze 9 KB chunked": 413,
        "GET /screener 41 symbols": 422, "GET /screener unknown": 404, "GET /scout limit 51": 422,
        "GET /scout limit nan": 422, "GET /portfolio/plan deposit 1e7": 422, "GET /portfolio/plan deposit -1": 422,
        "GET /chart period 99y": 422, "GET /decisions symbol unknown": 404, "GET /alerts 2 KB query": 414,
    }


def test_public_state_itself_refuses_changes_that_bypass_the_gate(public_and_local):
    direct = public_and_local[0]["direct"]
    assert "CHANGED" not in direct.values(), direct
    for label in ("store: save portfolio", "store: save signals", "store: remove a key"):
        assert direct[label].startswith("PublicDemoReadOnly"), (label, direct[label])
    for label in ("database: ORM insert", "database: raw DELETE", "database: raw CREATE", "endpoint called directly",
                  "startup scan called directly"):
        assert "readonly database" in direct[label] or "PublicDemoReadOnly" in direct[label], (label, direct[label])


def test_public_demo_calculates_exactly_like_the_interactive_demo(public_and_local):
    public, local = public_and_local
    assert public["calc"] == local["calc"]
    assert public["calc"]["review"] == {"VLMR": ["HOLD", 0, 0.0], "QNTX": ["REVIEW", 0, 0.0], "HRBL": ["ADD", 1, 27.35]}
    assert any(deposit == 250 for deposit, _ in public["calc"]["plan_250"])      # the what-if deposit was computed


def test_local_demo_stays_fully_interactive(public_and_local):
    _, local = public_and_local
    assert local["health"] == {"status": "ok", "mode": "demo", "public": False}
    expected = {k: 200 for k in PUBLIC_ALLOWED | PUBLIC_REFUSED}
    expected["POST /chat"] = 503                                  # hosted chat is off in every demo
    assert local["inventory"] == expected
    assert local["history_after_analyze"] == 1 and local["state_unchanged"] is False


def test_public_mode_requires_demo_mode(tmp_path):
    out = _run(["-c", "import src"], _clean_env(tmp_path, DEMO_MODE="false", DEMO_PUBLIC="true"))
    assert out.returncode != 0
    assert "DemoIsolationError" in out.stderr and "DEMO_PUBLIC requires DEMO_MODE=true" in out.stderr


def test_public_state_locks_are_refused_outside_public_mode():
    import backend.main  # noqa: F401  (normal mode: imports the app without demo mode)
    from src.db import database
    with pytest.raises(RuntimeError, match="public demo only"):
        demo_data.freeze_demo_state()
    with pytest.raises(RuntimeError, match="public demo only"):
        database.make_demo_database_read_only()
    assert demo_data.demo_state_frozen() is False


# Excessive requests: a real uvicorn server in public mode, its CPU-heavy route slowed down so the limits are reached
# deterministically.  Bounded both ways: requests over the limit are answered 503 (at once when the queue is full,
# after a short wait otherwise), cheap requests keep being served, nothing leaks, and the demo recovers.
LOAD = r'''
import json, os, socket, threading, time
import requests, uvicorn
import backend.main as api
api.PUBLIC_CONCURRENCY["heavy"] = (2, 3, 1.0)          # 2 running, 3 waiting, waits of at most 1 s
original = api.portfolio_source.get_portfolio
def slow_portfolio(*a, **k):
    time.sleep(float(os.environ["HOLD_SECONDS"]))
    return original(*a, **k)
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.05)
base, H = f"http://127.0.0.1:{port}", {"X-API-Key": os.environ["API_KEY"]}
requests.get(base + "/health", timeout=10)               # builds the middleware stack with the limits above
slots = None                                             # the gate's slot counters, found in the middleware chain
app = api.app.middleware_stack
while app is not None and slots is None:
    slots = getattr(app, "slots", None); app = getattr(app, "app", None)
# A response can reach the client just before the gate's `finally` releases its slot (on the stdlib asyncio loop
# the bytes leave at once), so the counters are read once every release has happened, not mid-flight.  Each
# release notifies; the wait is bounded, and a slot that is never released shows in the counters reported.
released = threading.Condition()
def notifying(release):
    def release_and_notify():
        release()
        with released:
            released.notify_all()
    return release_and_notify
for v in slots.values():
    v.release = notifying(v.release)
def counters():
    return {k: [v.active, v.queued] for k, v in slots.items()}
api.portfolio_source.get_portfolio = slow_portfolio
results, light = [], []
def heavy(i):
    t = time.monotonic(); r = requests.get(base + "/portfolio/review", headers=H, timeout=60)
    results.append([r.status_code, round(time.monotonic() - t, 2), r.headers.get("retry-after")])
threads = [threading.Thread(target=heavy, args=(i,)) for i in range(12)]
t0 = time.monotonic()
for t in threads:
    t.start(); time.sleep(0.02)
time.sleep(0.3)
for _ in range(5):                                       # cheap reads stay fast during the burst
    t = time.monotonic(); r = requests.get(base + "/alerts", headers=H, timeout=10)
    light.append([r.status_code, round(time.monotonic() - t, 2)])
for t in threads:
    t.join()
burst = round(time.monotonic() - t0, 2)
api.portfolio_source.get_portfolio = original
after = requests.get(base + "/portfolio/review", headers=H, timeout=60).status_code
with released:                                           # all slots back, or 10 s pass and the leak is reported
    released.wait_for(lambda: all(c == [0, 0] for c in counters().values()), timeout=10)
print("LOAD " + json.dumps({"heavy": sorted(results), "light": light, "burst_seconds": burst, "after": after,
                            "slots": counters()}))
server.should_exit = True
'''


def test_excessive_requests_are_rejected_quickly_and_the_demo_recovers(tmp_path):
    out = _run(["-c", LOAD], _clean_env(tmp_path, DEMO_PUBLIC="true", HOLD_SECONDS="3"), timeout=300)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("LOAD ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    load = json.loads(lines[-1][len("LOAD "):])
    codes = [r[0] for r in load["heavy"]]
    assert codes.count(200) == 2 and codes.count(503) == 10, load       # 2 slots held for 3 s; nothing else got in
    rejected = [r for r in load["heavy"] if r[0] == 503]
    assert all(r[2] == "5" for r in rejected)                          # Retry-After on every rejection
    assert sum(r[1] < 0.5 for r in rejected) == 7                      # queue full: answered at once
    assert sum(0.9 <= r[1] < 2.5 for r in rejected) == 3               # queued: answered after the 1 s wait
    assert all(code == 200 and seconds < 1.0 for code, seconds in load["light"])   # cheap reads unaffected
    assert load["burst_seconds"] < 8                                   # no unbounded waiting
    assert load["after"] == 200 and load["slots"] == {"light": [0, 0], "heavy": [0, 0]}   # recovered, nothing leaked


# The dashboard in public mode, against a real public API: state-changing controls are shown, disabled and
# explained; the calculations (Analyze) still run.
PUBLIC_DASHBOARD = r'''
import json, os, socket, threading, time
import uvicorn
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config("backend.main:app", host="127.0.0.1", port=port, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.05)
os.environ["API_URL"] = f"http://127.0.0.1:{port}"
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("src/dashboard.py", default_timeout=180)
at.run()
def disabled(key):
    found = [b for b in at.button if b.key == key]
    return found[0].disabled if found else None
report = {"exceptions": [str(e.value) for e in at.exception], "errors": [e.value for e in at.error],
          "captions": [c.value for c in at.caption],
          "disabled": {k: disabled(k) for k in ("scan_btn", "wide_scan_btn", "save_manual")},
          "snooze_disabled": [b.disabled for b in at.button if (b.key or "").startswith("snooze_")]}
analyze = next(b for b in at.button if b.label == "Analyze")
analyze.click().run()
report["after_analyze"] = {"exceptions": [str(e.value) for e in at.exception], "errors": [e.value for e in at.error],
                           "rendered": any("Log a decision" in m.value for m in at.markdown),
                           "disabled": {k: disabled(k) for k in ("dec_log", "analyze_watchlist", "rule_add")}}
print("DASH " + json.dumps(report))
server.should_exit = True
'''


def test_public_dashboard_disables_and_explains_state_changing_controls(tmp_path):
    out = _run(["-c", PUBLIC_DASHBOARD], _clean_env(tmp_path, DEMO_PUBLIC="true"), timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("DASH ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    d = json.loads(lines[-1][len("DASH "):])
    assert d["exceptions"] == [] and d["errors"] == []
    assert d["disabled"] == {"scan_btn": True, "wide_scan_btn": True, "save_manual": True}
    assert d["snooze_disabled"] and all(d["snooze_disabled"])
    assert any("Read-only public demo" in c for c in d["captions"])
    after = d["after_analyze"]
    assert after["exceptions"] == [] and after["errors"] == [] and after["rendered"]       # Analyze still works
    assert after["disabled"] == {"dec_log": True, "analyze_watchlist": True, "rule_add": True}


INTERACTIVE_API_STAND_IN = r'''
import http.server, json, os, threading
class Interactive(http.server.BaseHTTPRequestHandler):      # a demo API that is NOT read-only
    def do_GET(self):
        body = json.dumps({"status": "ok", "mode": "demo", "public": False}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
api = http.server.HTTPServer(("127.0.0.1", 0), Interactive)
threading.Thread(target=api.serve_forever, daemon=True).start()
os.environ["API_URL"] = f"http://127.0.0.1:{api.server_address[1]}"
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("src/dashboard.py", default_timeout=60)
at.run()
print("DASH " + json.dumps({"errors": [e.value for e in at.error], "markdown": len(at.markdown)}))
api.shutdown()
'''


def test_public_dashboard_refuses_an_api_that_accepts_changes(tmp_path):
    out = _run(["-c", INTERACTIVE_API_STAND_IN], _clean_env(tmp_path, DEMO_PUBLIC="true"), timeout=300)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("DASH ")]
    assert out.returncode == 0 and lines, out.stdout[-3000:] + out.stderr[-6000:]
    d = json.loads(lines[-1][len("DASH "):])
    assert d["errors"] and "read-only public demo but its API accepts changes" in d["errors"][0]
