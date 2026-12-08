"""
FastAPI backend for StockHelpAgent101.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs
from fastapi import FastAPI, Depends, HTTPException, status
from sqlalchemy.orm import Session
from starlette.routing import Match

from backend.dependencies import get_db, require_api_key
from backend.schemas import (
    AnalyzeRequest, AnalyzeResponse, ManualPortfolio,
    DecisionCreate, WatchlistAdd, AlertRuleCreate, SnoozeRequest, ChatRequest,
)
from src import StockAnalyzer, portfolio_source
from src.analysis.portfolio_advisor import PortfolioAdvisor
from src.demo_data import CHART_PERIODS, freeze_demo_state, is_demo_mode, is_demo_symbol, is_public_mode
from src.results import Verdict
from src.db.database import SessionLocal, init_db, make_demo_database_read_only
from src.db.models import AnalysisRecord, AlertRecord

_demo_state_summary: Optional[Dict[str, Any]] = None
_demo_seed_lock = threading.Lock()


def seed_demo_state() -> Dict[str, Any]:
    """Demo mode: build the deterministic starting state in this (API) process.  Idempotent.

    The API is the only owner of demo state: the fictional portfolio, the underdog shortlist and one
    startup scan, all produced by the same code the endpoints use, held in memory (the database too).
    Nothing is written to disk, so restarting the API recreates exactly this state.
    """
    global _demo_state_summary
    if not is_demo_mode():
        raise RuntimeError("seed_demo_state() runs in demo mode only")
    with _demo_seed_lock:
        if _demo_state_summary is not None:
            return _demo_state_summary
        from src import demo_data, wide_scan
        init_db()
        demo = demo_data.demo_portfolio()
        saved = portfolio_source.save_manual(cash=demo["cash"], holdings=demo["holdings"])
        config = StockAnalyzer().config
        shortlist = wide_scan.run_wide_scan({**wide_scan.DEFAULTS, **(config.get("wide_scan") or {})})
        db = SessionLocal()
        try:
            scan = monitor_scan(db)       # one scan through the endpoint's own code, so the signal feed is not empty
        finally:
            db.close()
        if is_public_mode():
            # Read-only public demo: the starting state is now final.  Besides the request gate below, the state
            # itself refuses changes: the in-memory store raises on any write, and SQLite runs query_only.
            freeze_demo_state()
            make_demo_database_read_only()
        _demo_state_summary = {
            "holdings": len(saved["holdings"]), "cash": saved["cash"],
            "shortlist": len(shortlist["candidates"]), "universe": shortlist["universe_size"],
            "scanned": scan["scanned"], "alerts": len(scan["new_alerts"]), "public": is_public_mode(),
        }
        print("[demo] state ready: {holdings} holdings, ${cash:.2f} cash, shortlist {shortlist} of {universe}, "
              "startup scan of {scanned} symbols with {alerts} alert(s)".format(**_demo_state_summary)
              + ("; read-only public mode" if _demo_state_summary["public"] else ""), flush=True)
        return _demo_state_summary


@asynccontextmanager
async def lifespan(_app):
    if is_demo_mode():
        # Demo: everything is built before the API serves its first request.  A failure propagates, so uvicorn
        # aborts startup and /health never answers; the demo is never reported ready with partial state.
        seed_demo_state()
    else:
        try:
            init_db()          # idempotent: creates any tables added since the database was first set up
        except Exception as exc:
            print(f"[api] could not initialise the database: {exc}", flush=True)
    yield


# The public demo publishes no interactive API documentation (the API is reachable only from the dashboard there).
_NO_DOCS = {"docs_url": None, "redoc_url": None, "openapi_url": None} if is_public_mode() else {}
app = FastAPI(title="StockHelpAgent101 API", version="1.0.0", lifespan=lifespan, **_NO_DOCS)

DbDep = Annotated[Session, Depends(get_db)]
# Every route except /health requires the X-API-Key header (see backend/dependencies.py).
AuthDep = Depends(require_api_key)


# ----------------------------------------------------------------------------- Read-only public demo
#
# DEMO_PUBLIC=true (on top of DEMO_MODE) is the variant meant for public hosting: visitors can explore and
# calculate, but nothing they do changes the state other visitors see.  This gate is the request-level half of
# that guarantee (the state-level half is in seed_demo_state above).  It is DEFAULT DENY: a request is served
# only if its method and route are listed in PUBLIC_ROUTES.  The route is resolved with Starlette's own matcher,
# the same one that dispatches the request, so no alternate spelling of a path reaches a handler unchecked.
# It also bounds what a request may cost: input size and values, and how many requests run or wait at once.

PUBLIC_ROUTES: Dict[Tuple[str, str], str] = {
    # cheap reads of the seeded state
    ("GET", "/health"): "light",
    ("GET", "/portfolio"): "light",
    ("GET", "/portfolio/status"): "light",
    ("GET", "/alerts"): "light",
    ("GET", "/decisions"): "light",
    ("GET", "/watchlist"): "light",
    ("GET", "/alert-rules"): "light",
    ("GET", "/monitor/shortlist"): "light",
    ("GET", "/chat/status"): "light",
    ("GET", "/history/{symbol}"): "light",
    ("GET", "/chart/{symbol}"): "light",
    ("GET", "/news/{symbol}"): "light",
    # calculations: read-only, but CPU-heavy, so fewer may run at once
    ("POST", "/analyze"): "heavy",                 # calculation only: the result is returned, not recorded
    ("GET", "/portfolio/review"): "heavy",
    ("GET", "/portfolio/plan"): "heavy",
    ("GET", "/portfolio/suggest/{symbol}"): "heavy",
    ("GET", "/signal/{symbol}"): "heavy",
    ("GET", "/screener"): "heavy",
    ("GET", "/scout"): "heavy",
}
# cost class -> (running at once, waiting at most, longest wait in seconds).  Beyond that: 503 + Retry-After.
PUBLIC_CONCURRENCY: Dict[str, Tuple[int, int, float]] = {"light": (16, 32, 10.0), "heavy": (2, 6, 20.0)}
PUBLIC_MAX_BODY_BYTES = 8 * 1024
PUBLIC_MAX_QUERY_BYTES = 1024
PUBLIC_MAX_SCREENER_SYMBOLS = 40
PUBLIC_MAX_SCOUT_LIMIT = 50
PUBLIC_MAX_DEPOSIT = 1_000_000.0
PUBLIC_READ_ONLY_MESSAGE = ("This is the read-only public demo: nothing here changes the shared demo state. "
                            "Run the demo locally (./start_demo.sh) to try this.")


class _Slots:
    """At most `running` requests at once, at most `waiting` more queued for up to `max_wait` seconds.

    Bounded both ways, so a burst of requests can neither pile up an unbounded queue nor hold connections open
    indefinitely: a request that cannot get a slot is answered 503 at once (queue full) or after `max_wait`."""

    def __init__(self, running: int, waiting: int, max_wait: float):
        self.running, self.waiting, self.max_wait = running, waiting, max_wait
        self.active = self.queued = 0
        self._lock = threading.Lock()

    def _take(self, queued: bool) -> bool:
        with self._lock:
            if self.active < self.running and (queued or self.queued == 0):     # waiters go first
                self.active += 1
                return True
            return False

    async def acquire(self) -> bool:
        if self._take(queued=False):
            return True
        with self._lock:
            if self.queued >= self.waiting:
                return False
            self.queued += 1
        try:
            deadline = time.monotonic() + self.max_wait
            while time.monotonic() < deadline:
                await asyncio.sleep(0.05)
                if self._take(queued=True):
                    return True
            return False
        finally:
            with self._lock:
                self.queued -= 1

    def release(self) -> None:
        with self._lock:
            self.active -= 1


def _values(query: Dict[str, List[str]], name: str) -> List[str]:
    return query.get(name) or []


def _public_input_problem(route: str, path_params: Dict[str, Any], query_string: bytes,
                          body: bytes) -> Optional[Tuple[int, str]]:
    """Why this request's input is not accepted in the public demo, or None.  Bounds the work any request can
    cause (and every cache keyed by a symbol) to the fictional universe and a few fixed options."""
    if len(query_string) > PUBLIC_MAX_QUERY_BYTES:
        return 414, "query string too long"
    try:
        query = parse_qs(query_string.decode("ascii"), keep_blank_values=True)
    except UnicodeDecodeError:
        return 400, "query string must be ASCII"
    symbols = [path_params["symbol"]] if "symbol" in path_params else []
    symbols += _values(query, "symbol")
    if route == "/analyze":
        try:
            payload = json.loads(body or b"null")
        except ValueError:
            return 422, "request body must be JSON"
        if not isinstance(payload, dict) or not isinstance(payload.get("symbol"), str):
            return 422, "request body must be {\"symbol\": \"...\"}"
        symbols.append(payload["symbol"])
    if route == "/screener":
        for value in _values(query, "symbols"):
            listed = [s.strip() for s in value.split(",") if s.strip()]
            if len(listed) > PUBLIC_MAX_SCREENER_SYMBOLS:
                return 422, f"at most {PUBLIC_MAX_SCREENER_SYMBOLS} symbols"
            symbols += listed
    for symbol in symbols:
        if not is_demo_symbol(symbol):
            return 404, "unknown symbol: the demo covers its fictional companies only"
    try:
        if route == "/scout" and any(not 1 <= int(v) <= PUBLIC_MAX_SCOUT_LIMIT for v in _values(query, "limit")):
            return 422, f"limit must be between 1 and {PUBLIC_MAX_SCOUT_LIMIT}"
        if route == "/portfolio/plan" and any(not 0 <= float(v) <= PUBLIC_MAX_DEPOSIT for v in _values(query, "deposit")):
            return 422, f"deposit must be between 0 and {PUBLIC_MAX_DEPOSIT:,.0f}"
    except ValueError:
        return 422, "invalid number"
    if route == "/chart/{symbol}" and any(v not in CHART_PERIODS for v in _values(query, "period")):
        return 422, "unsupported period"
    return None


async def _reply(send, status_code: int, detail: str, headers: Optional[List[Tuple[bytes, bytes]]] = None) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status_code,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            *(headers or [])]})
    await send({"type": "http.response.body", "body": body})


class PublicDemoGate:
    """ASGI middleware enforcing the read-only public demo (a no-op unless DEMO_PUBLIC and DEMO_MODE are on)."""

    def __init__(self, app, router):
        self.app, self.router = app, router
        self.slots = {cost: _Slots(*limits) for cost, limits in PUBLIC_CONCURRENCY.items()}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not is_public_mode():
            await self.app(scope, receive, send)
            return
        method = scope["method"].upper()
        route, path_params, other_method = None, {}, False
        for candidate in self.router.routes:
            match, child = candidate.matches(scope)
            if match is Match.FULL:
                route, path_params = candidate, child.get("path_params", {})
                break
            other_method = other_method or match is Match.PARTIAL
        if route is None:
            await _reply(send, 403 if other_method else 404, PUBLIC_READ_ONLY_MESSAGE if other_method else "Not Found")
            return
        cost = PUBLIC_ROUTES.get(("GET" if method == "HEAD" else method, getattr(route, "path", "")))
        if cost is None:
            await _reply(send, 403, PUBLIC_READ_ONLY_MESSAGE)
            return

        body = b""
        if method not in ("GET", "HEAD"):
            declared = dict(scope.get("headers") or []).get(b"content-length")
            if declared is not None and (not declared.isdigit() or int(declared) > PUBLIC_MAX_BODY_BYTES):
                await _reply(send, 413, "request body too large")
                return
            while True:                                      # also bounds bodies sent without a length
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body += message.get("body", b"")
                if len(body) > PUBLIC_MAX_BODY_BYTES:
                    await _reply(send, 413, "request body too large")
                    return
                if not message.get("more_body", False):
                    break

        problem = _public_input_problem(route.path, path_params, scope.get("query_string", b""), body)
        if problem:
            await _reply(send, *problem)
            return

        slots = self.slots[cost]
        if not await slots.acquire():
            await _reply(send, 503, "The public demo is busy right now; please try again in a few seconds.",
                         [(b"retry-after", b"5")])
            return
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        try:
            await self.app(scope, replay, send)
        finally:
            slots.release()


app.add_middleware(PublicDemoGate, router=app.router)


@app.get("/health")
def health() -> Dict[str, Any]:
    # "mode" lets the dashboard refuse to show demo branding over a live backend (and vice versa); "public" tells it
    # to present the read-only public demo.
    return {"status": "ok", "mode": "demo" if is_demo_mode() else "live", "public": is_public_mode()}


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    dependencies=[AuthDep],
    responses={
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Analysis failed"},
    },
)
def analyze(req: AnalyzeRequest, db: DbDep):
    try:
        analyzer = StockAnalyzer()
        result = analyzer.analyze_company(req.symbol.upper())
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    if not Verdict(result["recommendation"]).is_actionable:
        return result          # UNKNOWN / ERROR: report it, but don't record it as an analysis in the history
    if is_public_mode():
        return result          # public demo: a calculation only; visitors' analyses are not recorded in shared state

    record = AnalysisRecord(
        symbol=result["symbol"],
        company_name=result.get("company_name"),
        score=result.get("score"),
        recommendation=result.get("recommendation"),
        financial_data=result.get("financial_data"),
        linux_data=result.get("linux_data"),
    )
    db.add(record)
    db.commit()
    return result


@app.get("/history/{symbol}", dependencies=[AuthDep])
def history(symbol: str, db: DbDep):
    records = (
        db.query(AnalysisRecord)
        .filter(AnalysisRecord.symbol == symbol.upper())
        .order_by(AnalysisRecord.created_at.desc())
        .limit(50)
        .all()
    )
    return records


@app.get(
    "/portfolio",
    dependencies=[AuthDep],
    responses={status.HTTP_401_UNAUTHORIZED: {"description": "No Robinhood session and no manual portfolio"}},
)
def portfolio():
    """Live Robinhood portfolio if a cached session is valid, else the manual portfolio."""
    try:
        return portfolio_source.get_portfolio()
    except portfolio_source.PortfolioUnavailable as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))


@app.get("/portfolio/status", dependencies=[AuthDep])
def portfolio_status():
    return portfolio_source.status()


@app.get("/portfolio/review", dependencies=[AuthDep])
def portfolio_review():
    """For each stock you hold: ADD more, HOLD, or REVIEW -- from your position, cost, price setup and news."""
    from dataclasses import asdict
    from src.analysis.holdings_review import review_position
    from src.portfolio_source import total_equity
    try:
        portfolio = portfolio_source.get_portfolio()
    except portfolio_source.PortfolioUnavailable as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))

    analyzer = StockAnalyzer()
    reviews = []
    for symbol, h in (portfolio.get("holdings") or {}).items():
        if float(h.get("quantity") or 0) <= 0:
            continue
        try:
            financial = analyzer.financial_analyzer.get_data(symbol)
            opportunity = analyzer.opportunity.analyze(symbol, financial)
            news_data = analyzer.news_and_trend(symbol, financial.get("company_name"))
        except Exception as e:
            opportunity, news_data = {"status": "error", "error": str(e)}, {"status": "error"}
        reviews.append(asdict(review_position(symbol, portfolio, opportunity, news_data,
                                              analyzer.config, analyzer.config.get("review"))))
    return {
        "source": portfolio.get("source"),
        "total_equity": round(total_equity(portfolio), 2),
        "cash": portfolio.get("cash"),
        "reviews": reviews,
    }


_SIGNAL_CACHE: dict = {}          # symbol -> (fetched_at, (opportunity, news)); keeps deposit what-ifs fast
_SIGNAL_TTL_S = 600


def _signals(analyzer, symbol):
    import time
    from src import monitor, signal_cache
    shared = signal_cache.get(symbol, max_age_minutes=120)      # gathered by the monitor's latest scan: instant
    if shared is not None:
        return shared
    hit = _SIGNAL_CACHE.get(symbol)
    if hit and time.time() - hit[0] < _SIGNAL_TTL_S:
        return hit[1]
    try:
        value = monitor._fetch(analyzer, symbol)
    except Exception as e:
        value = ({"status": "error", "error": str(e)}, {"status": "error"})
    _SIGNAL_CACHE[symbol] = (time.time(), value)
    return value


@app.get("/portfolio/plan", dependencies=[AuthDep])
def portfolio_plan(deposit: float = None):
    """
    Where would new money go, and how much is worth adding?  Considers what you hold plus the
    watchlist, compares deposit scenarios, and suggests the smallest deposit that makes a purchase
    worth making under your own risk rules.  Advisory only. Slow on first call (fetches each symbol).
    """
    from src.analysis import allocation
    try:
        portfolio = portfolio_source.get_portfolio()
    except portfolio_source.PortfolioUnavailable as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))

    from src import wide_scan
    from src.analysis import evidence as evidence_mod
    from src.analysis.buy_idea import build_idea, stock_risk_profile

    analyzer = StockAnalyzer()
    held = [sym for sym, h in (portfolio.get("holdings") or {}).items() if float(h.get("quantity") or 0) > 0]
    shortlist = wide_scan.shortlist_symbols() if (analyzer.config.get("wide_scan") or {}).get("enabled", True) else []
    symbols = list(dict.fromkeys(held + list(analyzer.config.get("watchlist") or []) + shortlist))
    cfg = analyzer.config.get("allocation") or {}
    candidates = []
    for sym in symbols:
        opp, news_data = _signals(analyzer, sym)
        candidates.append(allocation.build_candidate(sym, portfolio, opp, news_data, analyzer.config, cfg))
    result = allocation.build_plan(portfolio, candidates, analyzer.config, cfg, extra_deposit=deposit)
    result["source"] = portfolio.get("source")
    result["considered"] = len(symbols)
    # Buy ideas for the best eligible names: sized from the portfolio (not cash), with reasons and history.
    ev = evidence_mod.load_evidence()
    ideas = []
    for c in sorted((c for c in candidates if c.blocked is None), key=lambda c: -(c.score or 0))[:5]:
        opp, _news = _signals(analyzer, c.symbol)
        try:
            closes = analyzer.opportunity.get_history(c.symbol, "1y")["Close"]
        except Exception:
            closes = None
        ideas.append(build_idea(c.symbol, c.price, c.score, list(c.reasons), portfolio, analyzer.config, ev,
                                stock_risk_profile(closes), float(cfg.get("min_ticket", 5)), float(cfg.get("min_opportunity", 55))))
    result["ideas"] = ideas
    result["evidence_age_days"] = (ev or {}).get("age_days")
    result["candidates"] = [
        {"symbol": c.symbol, "score": c.score, "tone": c.tone, "held": c.held, "eligible": c.blocked is None, "reasons": c.reasons}
        for c in candidates
    ]
    return result


@app.put("/portfolio/manual", dependencies=[AuthDep])
def save_manual_portfolio(body: ManualPortfolio):
    """Save holdings and cash by hand; used whenever there is no valid Robinhood session."""
    return portfolio_source.save_manual(body.cash, [h.model_dump() for h in body.holdings])


@app.get("/alerts", dependencies=[AuthDep])
def alerts(db: DbDep):
    rows = db.query(AlertRecord).order_by(AlertRecord.created_at.desc()).limit(100).all()
    return [
        {"id": r.id, "level": r.level, "message": r.message, "meta": r.meta or {},
         "created_at": r.created_at.isoformat() if r.created_at else None}
        for r in rows
    ]


@app.post("/monitor/scan", dependencies=[AuthDep])
def monitor_scan(db: DbDep):
    """Run one monitor scan now (holdings + watchlist). Slow: a few seconds per symbol."""
    from src import monitor
    analyzer = StockAnalyzer()
    symbols, held, portfolio = monitor.load_universe(analyzer.config, db=db)
    cfg = {**monitor.DEFAULTS, **(analyzer.config.get("monitor") or {})}
    from src import signal_cache
    from src.analysis import evidence as evidence_mod
    sink: dict = {}
    raised = monitor.scan_once(db, symbols, held, cfg, portfolio=portfolio, notifiers=[monitor.ntfy_notifier],
                               config=analyzer.config, evidence=evidence_mod.load_evidence(), signal_sink=sink,
                               history_fn=lambda sym: analyzer.opportunity.get_history(sym, "1y"))
    raised += monitor.check_alert_rules(db, notifiers=[monitor.ntfy_notifier])
    signal_cache.save(sink)
    return {"scanned": len(set(symbols)), "new_alerts": raised}


# ----------------------------------------------------------------------------- Decision log
@app.post("/decisions", dependencies=[AuthDep])
def log_decision(body: DecisionCreate, db: DbDep):
    """Record a decision you made (never an order). Lets the dashboard later show what actually happened."""
    from src.db.models import DecisionRecord
    from src.decision_log import ACTIONS, current_price

    action = body.action.upper()
    if action not in ACTIONS:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"action must be one of {ACTIONS}")
    price = body.price if body.price is not None else current_price(body.symbol.upper())
    row = DecisionRecord(symbol=body.symbol.upper(), action=action, amount_usd=body.amount_usd,
                         note=body.note, score=body.score, price=price)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "symbol": row.symbol, "action": row.action, "price": row.price}


@app.get("/decisions", dependencies=[AuthDep])
def list_decisions(db: DbDep, symbol: str = None):
    from src.db.models import DecisionRecord
    from src.decision_log import summarize, with_outcome

    q = db.query(DecisionRecord).order_by(DecisionRecord.created_at.desc())
    if symbol:
        q = q.filter(DecisionRecord.symbol == symbol.upper())
    rows = [
        {"id": r.id, "symbol": r.symbol, "action": r.action, "amount_usd": r.amount_usd, "note": r.note,
         "score": r.score, "price": r.price, "created_at": r.created_at.isoformat() if r.created_at else None}
        for r in q.limit(200).all()
    ]
    rows = [with_outcome(r) for r in rows]
    return {"decisions": rows, "track_record": summarize(rows)}


# ----------------------------------------------------------------------------- Watchlist
@app.get("/watchlist", dependencies=[AuthDep])
def get_watchlist(db: DbDep):
    from src.db.models import WatchlistItem
    rows = db.query(WatchlistItem).order_by(WatchlistItem.added_at.desc()).all()
    return [{"symbol": w.symbol, "note": w.note, "added_at": w.added_at.isoformat() if w.added_at else None} for w in rows]


@app.post("/watchlist", dependencies=[AuthDep])
def add_watchlist(body: WatchlistAdd, db: DbDep):
    from src.db.models import WatchlistItem
    symbol = body.symbol.upper()
    existing = db.query(WatchlistItem).filter(WatchlistItem.symbol == symbol).one_or_none()
    if existing:
        existing.note = body.note
    else:
        db.add(WatchlistItem(symbol=symbol, note=body.note))
    db.commit()
    return {"symbol": symbol, "status": "added"}


@app.delete("/watchlist/{symbol}", dependencies=[AuthDep])
def remove_watchlist(symbol: str, db: DbDep):
    from src.db.models import WatchlistItem
    db.query(WatchlistItem).filter(WatchlistItem.symbol == symbol.upper()).delete()
    db.commit()
    return {"symbol": symbol.upper(), "status": "removed"}


# ----------------------------------------------------------------------------- Custom alert rules
@app.get("/alert-rules", dependencies=[AuthDep])
def get_alert_rules(db: DbDep):
    from src.db.models import AlertRule
    rows = db.query(AlertRule).order_by(AlertRule.created_at.desc()).all()
    return [{"id": r.id, "symbol": r.symbol, "kind": r.kind, "threshold": r.threshold, "active": bool(r.active),
             "created_at": r.created_at.isoformat() if r.created_at else None,
             "triggered_at": r.triggered_at.isoformat() if r.triggered_at else None} for r in rows]


@app.post("/alert-rules", dependencies=[AuthDep])
def add_alert_rule(body: AlertRuleCreate, db: DbDep):
    from src.db.models import AlertRule
    if body.kind not in ("price_below", "price_above", "volume_x"):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="kind must be price_below, price_above, or volume_x")
    row = AlertRule(symbol=body.symbol.upper(), kind=body.kind, threshold=body.threshold, active=1)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "symbol": row.symbol, "kind": row.kind, "threshold": row.threshold}


@app.delete("/alert-rules/{rule_id}", dependencies=[AuthDep])
def remove_alert_rule(rule_id: int, db: DbDep):
    from src.db.models import AlertRule
    db.query(AlertRule).filter(AlertRule.id == rule_id).delete()
    db.commit()
    return {"id": rule_id, "status": "removed"}


# ----------------------------------------------------------------------------- Snooze
@app.post("/snooze", dependencies=[AuthDep])
def snooze(body: SnoozeRequest, db: DbDep):
    """Silence the built-in monitor for one symbol for N days -- doesn't touch your own alert rules."""
    from datetime import datetime, timedelta, timezone
    from src.db.models import AlertSnooze
    until = datetime.now(timezone.utc) + timedelta(days=body.days)
    symbol = body.symbol.upper()
    existing = db.query(AlertSnooze).filter(AlertSnooze.symbol == symbol).one_or_none()
    if existing:
        existing.until = until.replace(tzinfo=None)
    else:
        db.add(AlertSnooze(symbol=symbol, until=until.replace(tzinfo=None)))
    db.commit()
    return {"symbol": symbol, "until": until.isoformat()}


@app.get("/signal/{symbol}", dependencies=[AuthDep])
def signal(symbol: str):
    """Return buy-low / spike-setup signals for a symbol."""
    analyzer = StockAnalyzer()
    try:
        return analyzer.signal(symbol.upper())
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/screener", dependencies=[AuthDep])
def screener(symbols: str = None):
    """Rank the watchlist (or a comma-separated list) by opportunity score."""
    analyzer = StockAnalyzer()
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    try:
        return analyzer.screener(syms)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/scout", dependencies=[AuthDep])
def scout(limit: int = 10, max_market_cap: float = 10_000_000_000, min_off_high_pct: float = 15.0):
    """
    Scan a broad small/mid-cap universe (S&P 400/600) for "underdog" setups:
    stocks well off their 52-week high with a technical/valuation opportunity
    score suggesting renewed demand may be building. Slow (scans hundreds of
    symbols) -- expect this to take a while on first call.
    """
    analyzer = StockAnalyzer()
    try:
        if is_public_mode():
            return _public_scout(analyzer, limit, max_market_cap, min_off_high_pct)
        return analyzer.scout(limit=limit, max_market_cap=max_market_cap, min_off_high_pct=min_off_high_pct)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


_public_scout_scan: Optional[Dict[str, Any]] = None
_public_scout_lock = threading.Lock()


def _public_scout(analyzer, limit: int, max_market_cap: float, min_off_high_pct: float) -> Dict[str, Any]:
    """Public demo: the same answer as analyzer.scout(), without rescanning the universe on every request.

    A scout analyzes every instrument (about 16 CPU-seconds for the demo's 30) and only then applies the visitor's
    filters.  The public demo's data never changes, so the unfiltered scan is computed once per process and each
    request filters and ranks it exactly as scout() does: the ranking is a stable sort, so filtering the ranked
    list gives the same order as ranking the filtered one (tests/test_demo_mode.py compares the two)."""
    global _public_scout_scan
    with _public_scout_lock:
        if _public_scout_scan is None:
            _public_scout_scan = analyzer.scout(limit=10**9, max_market_cap=float("inf"), min_off_high_pct=float("-inf"))
        scan = _public_scout_scan
    matches = [c for c in scan["picks"]
               if not (c.get("market_cap") and c["market_cap"] > max_market_cap)
               and c.get("off_52w_high_pct") is not None and not c["off_52w_high_pct"] > -min_off_high_pct]
    return {"universe_size": scan["universe_size"], "candidates_found": len(matches), "picks": matches[:limit],
            "errors": scan["errors"]}


@app.get("/news/{symbol}", dependencies=[AuthDep])
def news(symbol: str):
    """Recent headlines for a symbol plus a buzz/trend read (coverage volume + sentiment shift)."""
    analyzer = StockAnalyzer()
    try:
        return analyzer.news_and_trend(symbol.upper())
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/monitor/shortlist", dependencies=[AuthDep])
def monitor_shortlist():
    """The underdog shortlist from the last wide scan (cheapest, best-setting-up small/mid-caps), or empty."""
    from src import wide_scan
    return wide_scan.load_shortlist() or {"generated_at": None, "age_hours": None, "candidates": []}


@app.post("/monitor/wide-scan", dependencies=[AuthDep])
def monitor_wide_scan():
    """Re-rank the whole S&P 400/600 by price now. Takes a few minutes (downloads about a thousand price histories)."""
    from src import wide_scan
    analyzer = StockAnalyzer()
    try:
        return wide_scan.run_wide_scan({**wide_scan.DEFAULTS, **(analyzer.config.get("wide_scan") or {})})
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"wide scan failed: {e}")


@app.get("/chart/{symbol}", dependencies=[AuthDep])
def chart(symbol: str, period: str = "1y"):
    """OHLC + MA50/MA200/RSI series for plotting a symbol's price trajectory."""
    analyzer = StockAnalyzer()
    try:
        return analyzer.chart_data(symbol.upper(), period=period)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/portfolio/suggest/{symbol}",
    dependencies=[AuthDep],
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "No Robinhood session and no manual portfolio"},
    },
)
def portfolio_suggest(symbol: str):
    """
    Combine an opportunity read on `symbol` with your Robinhood (or manual) cash/
    holdings to suggest a concrete, risk-limited position size. Advisory
    only -- never places an order.
    """
    analyzer = StockAnalyzer()
    try:
        opportunity = analyzer.opportunity.analyze(symbol.upper(), analyzer.financial_analyzer.get_data(symbol.upper()))
        portfolio = portfolio_source.get_portfolio()
        advisor = PortfolioAdvisor(analyzer.config)
        return {
            "opportunity": opportunity,
            "portfolio_source": portfolio.get("source"),
            "suggestion": advisor.suggest(symbol.upper(), opportunity, portfolio),
        }
    except portfolio_source.PortfolioUnavailable as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# ----------------------------------------------------------------------------- Chat agent
@app.get("/chat/status", dependencies=[AuthDep])
def chat_status():
    from src import chat_agent
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        return {"configured": False, "disabled": "demo", "detail": chat_agent.DEMO_DISABLED_MESSAGE,
                "model": None, "base_url": None}
    cfg = chat_agent.settings()
    return {"configured": chat_agent.is_configured(), "model": cfg["model"], "base_url": cfg["base_url"]}


@app.post("/chat", dependencies=[AuthDep])
def chat(body: ChatRequest):
    """Chat with the research assistant. It answers by calling this app's own tools; it cannot place orders."""
    from src import chat_agent
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=chat_agent.DEMO_DISABLED_MESSAGE)
    if not chat_agent.is_configured():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat model not configured: set HF_TOKEN (or CHAT_API_KEY / CHAT_BASE_URL) in .env")
    try:
        return chat_agent.chat([m.model_dump() for m in body.messages])
    except chat_agent.ChatError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
