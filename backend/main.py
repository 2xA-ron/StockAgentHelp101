"""
FastAPI backend for StockHelpAgent101.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""

import os
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Any, Dict, List, Optional
from fastapi import FastAPI, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.dependencies import get_db, require_api_key
from backend.schemas import (
    AnalyzeRequest, AnalyzeResponse, ManualPortfolio,
    DecisionCreate, WatchlistAdd, AlertRuleCreate, SnoozeRequest, ChatRequest,
)
from src import StockAnalyzer, portfolio_source
from src.analysis.portfolio_advisor import PortfolioAdvisor
from src.demo_data import is_demo_mode
from src.results import Verdict
from src.db.database import SessionLocal, init_db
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
        _demo_state_summary = {
            "holdings": len(saved["holdings"]), "cash": saved["cash"],
            "shortlist": len(shortlist["candidates"]), "universe": shortlist["universe_size"],
            "scanned": scan["scanned"], "alerts": len(scan["new_alerts"]),
        }
        print("[demo] state ready: {holdings} holdings, ${cash:.2f} cash, shortlist {shortlist} of {universe}, "
              "startup scan of {scanned} symbols with {alerts} alert(s)".format(**_demo_state_summary), flush=True)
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


app = FastAPI(title="StockHelpAgent101 API", version="1.0.0", lifespan=lifespan)

DbDep = Annotated[Session, Depends(get_db)]
# Every route except /health requires the X-API-Key header (see backend/dependencies.py).
AuthDep = Depends(require_api_key)


@app.get("/health")
def health() -> Dict[str, str]:
    from src.demo_data import is_demo_mode
    # "mode" lets the dashboard refuse to show demo branding over a live backend (and vice versa).
    return {"status": "ok", "mode": "demo" if is_demo_mode() else "live"}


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
        return analyzer.scout(limit=limit, max_market_cap=max_market_cap, min_off_high_pct=min_off_high_pct)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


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
