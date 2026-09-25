"""
Allocation plan: where would new money go, and how much is worth adding?

Pure functions (no network).  Advisory only: it never places orders.

How it decides
  * A candidate is a stock you hold or watch.  It is *eligible* only if its data is available,
    its setup score and recent news tone clear your thresholds, and (if held) it has not
    breached your stop-loss or drawn strongly negative news.
  * Money goes to eligible candidates best-score first.  Each gets up to a conviction-scaled
    target position (your max-position cap x score), never above the cap, never spending
    below your cash reserve.
  * The suggested deposit is the smallest scenario at which at least one purchase of
    `min_ticket` dollars or more becomes possible under those rules.  If nothing is
    eligible, no deposit is suggested: more cash would not change that.

The ranking score is a technical/valuation setup score, not a return forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.analysis.risk_manager import RiskManager
from src.portfolio_source import total_equity

DEFAULTS = {
    "min_opportunity": 55,
    "min_news_sentiment": 0.0,
    "thesis_check_sentiment": -0.2,
    "min_ticket": 10,
    "deposit_tiers": [0, 25, 50, 100, 250, 500, 1000],
}


@dataclass
class Candidate:
    symbol: str
    score: Optional[float]
    price: Optional[float]
    tone: Optional[float]
    held_equity: float = 0.0
    held: bool = False
    blocked: Optional[str] = None     # why it cannot receive new money; None = eligible
    reasons: List[str] = field(default_factory=list)


def _f(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_candidate(symbol: str, portfolio: Dict[str, Any], opportunity: Dict[str, Any], news: Dict[str, Any],
                    config: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Candidate:
    cfg = {**DEFAULTS, **(cfg or {})}
    risk = RiskManager(config)
    position = (portfolio.get("holdings") or {}).get(symbol) or {}
    held_equity = _f(position.get("equity")) or 0.0
    held = float(position.get("quantity") or 0) > 0
    price = _f(opportunity.get("latest_price")) or _f(position.get("price"))
    score = opportunity.get("opportunity_score")
    tone = news.get("recent_sentiment") if news.get("status") == "ok" else None
    c = Candidate(symbol, score, price, tone, held_equity, held, None, list((opportunity.get("reasons") or [])[:3]))

    if opportunity.get("status") != "ok" or score is None or not price:
        c.blocked = "price data unavailable"
    elif news.get("status") not in ("ok", "empty"):
        c.blocked = "news unavailable"
    elif held:
        cost = _f(position.get("average_buy_price"))
        if cost and risk.should_cut_loss(cost, price):
            c.blocked = f"down {abs(price / cost - 1) * 100:.0f}% from your cost, past your {risk.stop_loss_pct:.0f}% stop-loss: re-check, don't add"
        elif tone is not None and tone <= cfg["thesis_check_sentiment"]:
            c.blocked = f"recent news is strongly negative (tone {tone:+.2f}): re-check, don't add"
    if c.blocked is None:
        if score < cfg["min_opportunity"]:
            c.blocked = f"setup score {score:.0f} is below your {cfg['min_opportunity']} threshold"
        elif tone is not None and tone < cfg["min_news_sentiment"]:
            c.blocked = f"recent news tone {tone:+.2f} is below your {cfg['min_news_sentiment']:+.2f} threshold"
    return c


def plan(portfolio: Dict[str, Any], candidates: List[Candidate], deposit: float, config: Dict[str, Any],
         cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Allocate `portfolio` cash plus a hypothetical `deposit` across eligible candidates."""
    cfg = {**DEFAULTS, **(cfg or {})}
    risk = RiskManager(config)
    equity = total_equity(portfolio)
    cash = _f(portfolio.get("buying_power") if portfolio.get("buying_power") is not None else portfolio.get("cash")) or 0.0
    new_total, new_cash = equity + deposit, cash + deposit
    remaining = risk.spendable_cash(new_cash, new_total)
    cap_dollars = new_total * risk.max_position_pct / 100

    allocations, skipped = [], []
    for c in sorted((c for c in candidates if c.blocked is None), key=lambda c: -(c.score or 0)):
        target_position = risk.position_size(new_total, (c.score or 0) / 100)      # conviction-scaled slice of the cap
        room = max(0.0, min(target_position, cap_dollars) - c.held_equity)
        amount = min(room, remaining)
        if amount < cfg["min_ticket"]:
            why = ("already at or above its target size" if room < cfg["min_ticket"]
                   else "not enough spendable cash left after your reserve")
            skipped.append({"symbol": c.symbol, "reason": why})
            continue
        remaining -= amount
        allocations.append({
            "symbol": c.symbol, "dollars": round(amount, 2), "approx_shares": round(amount / c.price, 2),
            "score": c.score, "held": c.held, "pct_of_new_total": round((c.held_equity + amount) / new_total * 100, 1),
        })

    spent = sum(a["dollars"] for a in allocations)
    largest = max([(c.held_equity + next((a["dollars"] for a in allocations if a["symbol"] == c.symbol), 0)) for c in candidates] or [0])
    return {
        "deposit": deposit, "new_total": round(new_total, 2), "allocated": round(spent, 2),
        "cash_after": round(new_cash - spent, 2), "allocations": allocations, "skipped": skipped,
        "deployment_pct": round(spent / deposit * 100, 1) if deposit > 0 else None,   # how much of the deposit could be invested
        "largest_position_pct": round(largest / new_total * 100, 1) if new_total else None,
    }


def deposit_to_fit_cap(portfolio: Dict[str, Any], candidates: List[Candidate], config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Cash needed to bring your most over-weight holding down to the position cap, if any is over it."""
    risk = RiskManager(config)
    equity = total_equity(portfolio)
    over = [c for c in candidates if c.held and equity and c.held_equity / equity * 100 > risk.max_position_pct]
    if not over:
        return None
    worst = max(over, key=lambda c: c.held_equity)
    needed = worst.held_equity / (risk.max_position_pct / 100) - equity
    return {"symbol": worst.symbol, "weight_pct": round(worst.held_equity / equity * 100, 1), "deposit_needed": round(max(0.0, needed), 2)}


def build_plan(portfolio: Dict[str, Any], candidates: List[Candidate], config: Dict[str, Any],
               cfg: Optional[Dict[str, Any]] = None, extra_deposit: Optional[float] = None) -> Dict[str, Any]:
    cfg = {**DEFAULTS, **(cfg or {})}
    tiers = sorted({float(t) for t in cfg["deposit_tiers"]} | ({float(extra_deposit)} if extra_deposit else set()))
    scenarios = [plan(portfolio, candidates, d, config, cfg) for d in tiers]
    eligible = [c for c in candidates if c.blocked is None]

    recommended = None
    verdict = "no_candidates"
    if eligible:
        hit = next((s for s in scenarios if s["allocated"] >= cfg["min_ticket"]), None)
        if hit is None:
            verdict = "needs_larger_deposit"
        else:
            recommended, verdict = hit["deposit"], ("act_now" if hit["deposit"] == 0 else "deposit_suggested")
    risk = RiskManager(config)
    cap_now = total_equity(portfolio) * risk.max_position_pct / 100
    notes = []
    chosen = next((s for s in scenarios if s["deposit"] == recommended and recommended), None)
    if chosen and chosen["deployment_pct"] is not None and chosen["deployment_pct"] < 50:
        notes.append(
            f"Under your position cap and cash reserve only ${chosen['allocated']:,.2f} "
            f"({chosen['deployment_pct']:.0f}%) of a ${chosen['deposit']:,.0f} deposit could be invested; the rest would sit in cash. "
            "Few eligible stocks and a small per-position cap limit how much can be deployed."
        )
    if cap_now < cfg["min_ticket"]:
        notes.append(
            f"Your {risk.max_position_pct:.0f}% position cap is ${cap_now:,.2f} at today's account size, below the "
            f"${cfg['min_ticket']:,.0f} minimum purchase. At this size the cap, not the stock, is what limits you: "
            "a larger account, a higher max_position_size_percent, or a lower min_ticket would change the picture."
        )
    return {
        "verdict": verdict,
        "recommended_deposit": recommended,
        "notes": notes,
        "cap_dollars_now": round(cap_now, 2),
        "scenarios": scenarios,
        "eligible": [c.symbol for c in sorted(eligible, key=lambda c: -(c.score or 0))],
        "blocked": [{"symbol": c.symbol, "reason": c.blocked, "held": c.held} for c in candidates if c.blocked],
        "cap_fix": deposit_to_fit_cap(portfolio, candidates, config),
        "total_equity": round(total_equity(portfolio), 2),
        "max_position_pct": RiskManager(config).max_position_pct,
        "min_ticket": cfg["min_ticket"],
    }
