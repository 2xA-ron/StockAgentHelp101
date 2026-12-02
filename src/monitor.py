"""
News + price monitor.

Scans your holdings and watchlist and raises an alert when a stock is BOTH
depressed (well below its 52-week high) AND getting more, and more positive,
news coverage.  It is a screening aid, not a prediction: news-driven moves are
often priced in before you read the article.  It never places orders.

Levels:
  UNKNOWN  a data source failed; never treated as neutral, never alerted
  NONE     no signal
  WATCH    cheap + coverage heating up with positive tone
  STRONG   WATCH plus the technical setup is also turning up
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

import requests

from src.analysis import return_model

DEFAULTS = {
    "interval_minutes": 30,
    "pause_between_symbols_s": 3,
    "cheap_off_high_pct": 15,
    "min_buzz": 65,
    "min_recent_sentiment": 0.05,
    "strong_min_opportunity": 55,
    "dedupe_hours": 24,
}


@dataclass(frozen=True)
class Signal:
    level: str
    reasons: List[str] = field(default_factory=list)


def evaluate(opportunity: Dict[str, Any], news: Dict[str, Any], cfg: Dict[str, Any]) -> Signal:
    """Pure decision: no network, no I/O."""
    if opportunity.get("status") != "ok":
        return Signal("UNKNOWN", [f"price data unavailable ({opportunity.get('status')})"])
    if news.get("status") != "ok":
        return Signal("UNKNOWN", [f"news unavailable ({news.get('status')})"])

    off_high = (opportunity.get("valuation") or {}).get("off_52w_high_pct")
    if off_high is None or off_high > -cfg["cheap_off_high_pct"]:
        return Signal("NONE", [])

    buzz = news.get("buzz_score", 0)
    recent = news.get("recent_sentiment", 0)
    if buzz < cfg["min_buzz"] or recent < cfg["min_recent_sentiment"]:
        return Signal("NONE", [])

    coverage = ""
    if news.get("coverage_ratio") is not None:
        coverage = f"{news['articles_24h']} headlines in 24h vs ~{news['baseline_per_day']:.0f}/day usual, "
    reasons = [
        f"{abs(off_high):.0f}% below its 52-week high",
        f"news coverage heating up ({coverage}buzz {buzz:.0f}/100, recent tone {recent:+.2f})",
    ]
    score = opportunity.get("opportunity_score") or 0
    if score >= cfg["strong_min_opportunity"]:
        reasons.append(f"technical setup turning up (opportunity score {score:.0f})")
        return Signal("STRONG", reasons)
    return Signal("WATCH", reasons)


def _recently_alerted(db, symbol: str, level: str, hours: int, now: datetime) -> bool:
    from src.db.models import AlertRecord
    since = now - timedelta(hours=hours)
    rows = db.query(AlertRecord).filter(AlertRecord.created_at >= since).all()
    return any((r.meta or {}).get("symbol") == symbol and (r.meta or {}).get("signal") == level for r in rows)


def _fetch(analyzer, symbol: str):
    financial = analyzer.financial_analyzer.get_data(symbol)
    opportunity = analyzer.opportunity.analyze(symbol, financial)
    news = analyzer.news_and_trend(symbol, financial.get("company_name"))
    return opportunity, news


def ntfy_notifier(alert: Dict[str, Any]) -> None:
    """Optional push notification; only active if NTFY_URL is set (e.g. http://localhost:8091/mytopic)."""
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        return                      # the demo never sends push notifications
    url = os.getenv("NTFY_URL")
    if not url:
        return
    requests.post(url, data=alert["message"].encode(), headers={"Title": f"{alert['symbol']} {alert['signal']}"}, timeout=10)


def idea_summary(idea: Dict[str, Any]) -> str:
    """One paragraph for the alert text; the structured idea (amount, funding, risk, evidence) is in the alert's meta."""
    if not idea or not idea.get("amount"):
        return ""
    out = f" Idea: about ${idea['amount']:,.0f} (about {idea['approx_shares']:.3f} shares), if you choose to"
    dep = (idea.get("funding") or {}).get("deposit_needed") or 0
    out += f"; you'd need to add about ${dep:,.0f} first (cash ${idea['funding']['cash_now']:,.2f})." if dep else "."
    ev = idea.get("evidence")
    if ev:
        st, base = ev["stats"], ev["baseline"]
        out += (f" History: cheap stocks starting to turn returned a median {st['median_pct']:+.1f}% over the next month vs "
                f"{base['median_pct']:+.1f}% for an average stock-day; the worst 1 in 10 lost {abs(st['p10_pct']):.0f}%+.")
        if idea.get("caution"):
            out += f" {idea['caution']}"
    return out


def scan_once(
    db,
    symbols: Iterable[str],
    held: Iterable[str] = (),
    cfg: Optional[Dict[str, Any]] = None,
    fetch: Optional[Callable[[str], Any]] = None,
    portfolio: Optional[Dict[str, Any]] = None,
    notifiers: Iterable[Callable[[Dict[str, Any]], None]] = (),
    now: Optional[datetime] = None,
    sleep: Callable[[float], None] = time.sleep,
    config: Optional[Dict[str, Any]] = None,
    evidence: Optional[Dict[str, Any]] = None,
    history_fn: Optional[Callable[[str], Any]] = None,
    signal_sink: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Scan symbols one at a time; persist and notify each new signal once."""
    from src.db.models import AlertRecord

    cfg = {**DEFAULTS, **(cfg or {})}
    now = now or datetime.now(timezone.utc)
    held_set = {s.upper() for s in held}
    if fetch is None:
        from src.stock_analyzer import StockAnalyzer
        analyzer = StockAnalyzer()
        fetch = lambda sym: _fetch(analyzer, sym)  # noqa: E731

    raised: List[Dict[str, Any]] = []
    snoozed = snoozed_symbols(db, now)
    for i, symbol in enumerate(dict.fromkeys(s.upper() for s in symbols)):
        if symbol in snoozed:
            continue
        if i:
            sleep(cfg["pause_between_symbols_s"])
        try:
            opportunity, news = fetch(symbol)
            if signal_sink is not None:
                signal_sink[symbol] = {"opportunity": opportunity, "news": news}
            signal = evaluate(opportunity, news, cfg)
        except Exception as exc:  # one bad symbol must not stop the scan
            print(f"[monitor] {symbol}: {exc}")
            continue
        if signal.level not in ("WATCH", "STRONG"):
            continue
        if _recently_alerted(db, symbol, signal.level, cfg["dedupe_hours"], now):
            continue

        suggestion = None
        if portfolio is not None:
            from src.analysis.portfolio_advisor import PortfolioAdvisor
            suggestion = PortfolioAdvisor().suggest(symbol, opportunity, portfolio)

        idea = None
        if portfolio is not None and config is not None:
            from src.analysis.buy_idea import build_idea, stock_risk_profile
            try:
                closes = history_fn(symbol)["Close"] if history_fn else None
            except Exception:
                closes = None
            idea = build_idea(symbol, opportunity.get("latest_price"), opportunity.get("opportunity_score"),
                              list(signal.reasons) + list(opportunity.get("reasons") or [])[:3], portfolio, config, evidence,
                              stock_risk_profile(closes), float((config.get("allocation") or {}).get("min_ticket", 5)),
                              float((config.get("allocation") or {}).get("min_opportunity", 55)))

        message = f"{symbol} [{signal.level}]{' (you hold this)' if symbol in held_set else ''}: " + "; ".join(signal.reasons)
        if idea and idea.get("amount"):
            message += "." + idea_summary(idea)
        elif suggestion and suggestion.get("status") == "ok":
            message += f". Within your limits: up to {suggestion['suggested_shares']} share(s) (${suggestion['suggested_dollars']:.2f})"
        alert = {"symbol": symbol, "signal": signal.level, "message": message,
                 "held": symbol in held_set, "reasons": signal.reasons, "suggestion": suggestion, "idea": idea,
                 "headlines": [h.get("title") for h in news.get("headlines", [])[:3]]}
        db.add(AlertRecord(level="info", message=message, meta=alert, created_at=now.replace(tzinfo=None)))
        db.commit()
        print(f"[ALERT] {message}")
        for notify in notifiers:
            try:
                notify(alert)
            except Exception as exc:
                print(f"[monitor] notifier failed: {exc}")
        raised.append(alert)
    return raised


def user_watchlist_symbols(db) -> List[str]:
    from src.db.models import WatchlistItem
    return [w.symbol for w in db.query(WatchlistItem).all()]


def snoozed_symbols(db, now: Optional[datetime] = None) -> set:
    from src.db.models import AlertSnooze
    now = now or datetime.now(timezone.utc)
    return {s.symbol for s in db.query(AlertSnooze).all()
            if s.until and s.until.replace(tzinfo=timezone.utc) > now}


def check_alert_rules(db, notifiers: Iterable[Callable[[Dict[str, Any]], None]] = (),
                      now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Your own price/volume trip-wires, separate from the built-in cheap+heating-up monitor.
    Each rule fires once (then deactivates) so it doesn't repeat the same alert every scan."""
    from src.db.models import AlertRecord, AlertRule
    from src.analysis import opportunity as opportunity_mod

    now = now or datetime.now(timezone.utc)
    opp = opportunity_mod.OpportunityAnalyzer()
    raised: List[Dict[str, Any]] = []
    for rule in db.query(AlertRule).filter(AlertRule.active == 1).all():
        try:
            hist = opp.get_history(rule.symbol, "3mo")
            if hist is None or hist.empty:
                continue
            price = float(hist["Close"].iloc[-1])
            vol = float(hist["Volume"].iloc[-1])
            base_vol = float(hist["Volume"].iloc[-21:-1].median()) if len(hist) >= 21 else None
        except Exception as exc:
            print(f"[monitor] alert rule {rule.symbol}: {exc}")
            continue

        hit, detail = False, ""
        if rule.kind == "price_below" and price <= rule.threshold:
            hit, detail = True, f"price ${price:.2f} at or below your ${rule.threshold:.2f} alert"
        elif rule.kind == "price_above" and price >= rule.threshold:
            hit, detail = True, f"price ${price:.2f} at or above your ${rule.threshold:.2f} alert"
        elif rule.kind == "volume_x" and base_vol:
            ratio = vol / base_vol
            if ratio >= rule.threshold:
                hit, detail = True, f"volume {ratio:.1f}x normal (your alert: {rule.threshold:.1f}x)"
        if not hit:
            continue

        message = f"{rule.symbol} [YOUR ALERT]: {detail}"
        alert = {"symbol": rule.symbol, "signal": "RULE", "message": message, "held": False,
                 "reasons": [detail], "suggestion": None, "idea": None, "headlines": []}
        db.add(AlertRecord(level="info", message=message, meta=alert, created_at=now.replace(tzinfo=None)))
        rule.active = 0
        rule.triggered_at = now.replace(tzinfo=None)
        db.commit()
        print(f"[ALERT] {message}")
        for notify in notifiers:
            try:
                notify(alert)
            except Exception as exc:
                print(f"[monitor] notifier failed: {exc}")
        raised.append(alert)
    return raised


def load_universe(config: Dict[str, Any], shortlist: Optional[List[str]] = None, db=None):
    """Watchlist + the wide-scan shortlist + everything you hold + anything you added yourself;
    also returns the portfolio (or None)."""
    from src import portfolio_source, wide_scan
    wide = {**wide_scan.DEFAULTS, **(config.get("wide_scan") or {})}
    if shortlist is None:
        shortlist = wide_scan.shortlist_symbols() if wide["enabled"] else []
    user_added = user_watchlist_symbols(db) if db is not None else []
    symbols = list(config.get("watchlist") or []) + list(shortlist) + user_added
    try:
        portfolio = portfolio_source.get_portfolio()
    except portfolio_source.PortfolioUnavailable:
        return symbols, [], None
    held = [s for s, h in (portfolio.get("holdings") or {}).items() if float(h.get("quantity") or 0) > 0]
    return symbols + held, held, portfolio


def refresh_shortlist_if_stale(config: Dict[str, Any]) -> None:
    """Run the wide scan (about 2-3 minutes) when the persisted shortlist is missing or older than the interval."""
    from src import wide_scan
    wide = {**wide_scan.DEFAULTS, **(config.get("wide_scan") or {})}
    if not wide["enabled"] or not wide_scan.is_stale(wide):
        return
    print("[monitor] refreshing the underdog shortlist (wide scan)...", flush=True)
    try:
        r = wide_scan.run_wide_scan(wide)
        print(f"[monitor] wide scan: {r['with_history']}/{r['universe_size']} stocks priced in {r['seconds']:.0f}s, "
              f"shortlist of {len(r['candidates'])}: {', '.join(c['symbol'] for c in r['candidates'][:10])}...", flush=True)
    except Exception as exc:                # a failed refresh keeps using the previous shortlist, if any
        print(f"[monitor] wide scan failed: {exc}", flush=True)


def refresh_evidence_if_stale(config: Dict[str, Any]) -> None:
    """Re-run the historical study (about a minute) when it is missing or older than its refresh interval."""
    from src.analysis import evidence
    ecfg = {**evidence.DEFAULTS, **(config.get("evidence") or {})}
    if not evidence.is_stale(ecfg):
        return
    print("[monitor] refreshing the historical evidence study...", flush=True)
    try:
        r = evidence.run_study(ecfg)
        print(f"[monitor] evidence: {r['pattern']['n']} events over {r['stocks']} stocks, verdict {r['verdict']}", flush=True)
    except Exception as exc:               # keep using the previous study, if any
        print(f"[monitor] evidence refresh failed: {exc}", flush=True)


def refresh_model_if_stale(config: Dict[str, Any]) -> None:
    """Retrain the return model (about two minutes) when it is missing or old."""
    ml_cfg = {**return_model.DEFAULTS, **(config.get("ml") or {})}
    if not return_model.is_stale(ml_cfg):
        return
    print("[monitor] retraining the return model...", flush=True)
    try:
        m = return_model.run_training(ml_cfg)
        ev = m.get("evaluation") or {}
        print(f"[monitor] return model: verdict {m.get('verdict')}, IC {ev.get('mean_rank_ic')}, t {ev.get('ic_t_stat')}", flush=True)
    except Exception as exc:               # keep using the previous model, if any
        print(f"[monitor] model retrain failed: {exc}", flush=True)


def run_forever() -> None:
    import yaml
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        raise SystemExit("[monitor] background monitoring is not part of the demo: alerts come only from the scan "
                         "run at startup or from the dashboard's Scan button.")
    from src.db.database import SessionLocal, init_db

    init_db()
    failures = 0
    print(f"[monitor] started {datetime.now(timezone.utc).isoformat(timespec='seconds')}", flush=True)
    while True:
        with open("config.yaml") as f:
            config = yaml.safe_load(f) or {}
        cfg = {**DEFAULTS, **(config.get("monitor") or {})}
        try:
            refresh_shortlist_if_stale(config)
            refresh_evidence_if_stale(config)
            refresh_model_if_stale(config)
            db = SessionLocal()
            started = time.time()
            try:
                symbols, held, portfolio = load_universe(config, db=db)
                from src import signal_cache
                from src.analysis import evidence
                from src.stock_analyzer import StockAnalyzer
                analyzer = StockAnalyzer()
                sink: Dict[str, Any] = {}
                raised = scan_once(db, symbols, held, cfg, portfolio=portfolio, notifiers=[ntfy_notifier], config=config,
                                   evidence=evidence.load_evidence(), signal_sink=sink,
                                   history_fn=lambda sym: analyzer.opportunity.get_history(sym, "1y"))
                raised += check_alert_rules(db, notifiers=[ntfy_notifier])
                signal_cache.save(sink)
            finally:
                db.close()
            failures = 0
        except Exception as exc:
            failures += 1
            print(f"[monitor] scan failed ({failures}): {exc}", flush=True)
        base = cfg["interval_minutes"] * 60
        delay = min(base * (2 ** failures), 6 * 3600) if failures else base
        if not failures:   # heartbeat: proves the loop is alive even when nothing qualifies
            print(f"[monitor] {datetime.now(timezone.utc).isoformat(timespec='seconds')} scanned "
                  f"{len(set(symbols))} symbols in {time.time() - started:.0f}s, {len(raised)} new alert(s); "
                  f"next scan in ~{delay / 60:.0f} min", flush=True)
        time.sleep(delay * random.uniform(0.9, 1.1))


if __name__ == "__main__":
    run_forever()
