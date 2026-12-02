"""
Holdings review: for each stock you own, should you add more, hold, or take a second look?

Advisory only.  ADD is deliberately hard to earn: the position must be under your
max-position cap, you must have cash above your reserve, and both the technical setup
and recent news must support it.  REVIEW means "look at this again", not "sell".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.analysis.portfolio_advisor import PortfolioAdvisor
from src.analysis.risk_manager import RiskManager
from src.portfolio_source import total_equity

DEFAULTS = {"add_min_opportunity": 55, "add_min_news_sentiment": 0.0, "thesis_check_sentiment": -0.2}


@dataclass
class PositionReview:
    symbol: str
    action: str                      # ADD | HOLD | REVIEW | UNKNOWN
    reasons: List[str] = field(default_factory=list)
    add_shares: int = 0
    add_dollars: float = 0.0
    weight_pct: Optional[float] = None
    gain_loss_pct: Optional[float] = None


def _f(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def review_position(symbol: str, portfolio: Dict[str, Any], opportunity: Dict[str, Any],
                    news: Dict[str, Any], config: Dict[str, Any], review_cfg: Optional[Dict[str, Any]] = None) -> PositionReview:
    cfg = {**DEFAULTS, **(review_cfg or {})}
    risk = RiskManager(config)
    position = (portfolio.get("holdings") or {}).get(symbol) or {}
    value = total_equity(portfolio)
    equity = _f(position.get("equity")) or 0.0
    weight = round(equity / value * 100, 1) if value else None

    cost = _f(position.get("average_buy_price"))
    price = _f(position.get("price")) or opportunity.get("latest_price")
    gain = round((price / cost - 1) * 100, 1) if cost and price else None

    base = dict(symbol=symbol, weight_pct=weight, gain_loss_pct=gain)
    if opportunity.get("status") != "ok":
        return PositionReview(action="UNKNOWN", reasons=[f"price data unavailable ({opportunity.get('status')})"], **base)
    if news.get("status") not in ("ok", "empty"):
        return PositionReview(action="UNKNOWN", reasons=[f"news unavailable ({news.get('status')})"], **base)

    # 1) Risk first: a breached stop-loss or strongly negative news means look again, don't add.
    if cost and price and risk.should_cut_loss(cost, price):
        return PositionReview(action="REVIEW", reasons=[
            f"down {abs(gain):.0f}% from your cost, past your {risk.stop_loss_pct:.0f}% stop-loss"], **base)
    recent = news.get("recent_sentiment") or 0.0
    if news.get("status") == "ok" and recent <= cfg["thesis_check_sentiment"]:
        return PositionReview(action="REVIEW", reasons=[
            f"recent headlines are strongly negative (tone {recent:+.2f}); re-check why you own it"], **base)

    # 2) Should you add?  Size and limits come from the same advisor used everywhere else.
    suggestion = PortfolioAdvisor(config).suggest(symbol, opportunity, portfolio)
    reasons: List[str] = []
    score = opportunity.get("opportunity_score") or 0
    if weight is not None and weight > risk.max_position_pct:
        reasons.append(f"already {weight:.0f}% of your portfolio, over your {risk.max_position_pct:.0f}% cap; adding raises concentration")
    if score < cfg["add_min_opportunity"]:
        reasons.append(f"setup not compelling (opportunity score {score:.0f}, need {cfg['add_min_opportunity']})")
    if news.get("status") == "ok" and recent < cfg["add_min_news_sentiment"]:
        reasons.append(f"recent news tone is negative ({recent:+.2f})")
    if suggestion.get("status") == "ok" and suggestion["suggested_shares"] == 0:
        # The sizing constraint that stopped an add: cash, the conviction target, or a whole share not fitting.
        # The cap note is used only when the over-cap reason above was not already given; the setup reason
        # ("Opportunity score too low") is already stated above.
        over_cap = weight is not None and weight > risk.max_position_pct
        for n in suggestion.get("notes") or []:
            if any(s in n for s in ("buying power", "reserve", "conviction-based target")) or (
                    "max position size" in n and not over_cap):
                reasons.append(n)

    shares = suggestion.get("suggested_shares", 0) if suggestion.get("status") == "ok" else 0
    if not reasons and shares > 0:
        reasons = [f"setup score {score:.0f}", f"news tone {recent:+.2f}",
                   f"room under your {risk.max_position_pct:.0f}% cap and conviction target, and cash above your reserve"]
        return PositionReview(action="ADD", reasons=reasons, add_shares=shares,
                              add_dollars=suggestion["suggested_dollars"], **base)
    return PositionReview(action="HOLD", reasons=reasons or ["no reason to add or change"], **base)
