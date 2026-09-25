"""
Buy ideas: "this looks worth buying if you choose to, at about $X, and here is why".

Pure functions (no network).  Advisory only; nothing here places an order.

The amount is sized from your PORTFOLIO and risk rules, not from the cash you happen to hold, so it works when
you have not funded the account yet: it says what would be sensible at your current size and how much you would
need to add first.

  amount     = your position cap x the stock's setup score (conviction), minus what you already hold,
               limited to the cap, and dropped if under the minimum purchase
  funding    = the deposit needed so that after buying you still keep your cash reserve
  risk       = the stop-loss distance in dollars, this stock's own recent 21-day range, and the historical
               worst-1-in-10 outcome of the pattern applied to this amount
  evidence   = historical results for "cheap and starting to turn" (src/analysis/evidence.py), described with
               their limits; if history shows no edge, the idea says so
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.risk_manager import RiskManager
from src.portfolio_source import total_equity


# Reasons from the setup analyzer that describe a concern rather than a point in favour.
_CONCERN = re.compile(r"rich p/e|expensive growth|no positive p/e|price below 50-day|overbought|declin|negative|"
                      r"weak|shrink|below 50|falling|selling|distribution|trading near 52-week high", re.I)


def split_reasons(reasons: List[str]) -> tuple:
    """(in favour, watch-outs), de-duplicated.  The setup analyzer lists both kinds together."""
    favour, concerns = [], []
    for r in reasons:
        if not r or r in favour or r in concerns:
            continue
        if any("52-week high" in x for x in favour + concerns) and "52-week high" in r and not _CONCERN.search(r):
            continue                                    # "23% below its high" and "23% off high" say the same thing
        (concerns if _CONCERN.search(r) else favour).append(r)
    return favour, concerns


def _pts(x: float) -> str:
    """Signed percentage points, never '-0.0'."""
    x = round(float(x), 1)
    return f"{0.0:+.1f}".replace("+", "") if x == 0 else f"{x:+.1f}"


def stock_risk_profile(close: Optional[pd.Series], horizon: int = 21) -> Optional[Dict[str, Any]]:
    """This stock's own past-year range of 21-day returns (10th/median/90th percentile)."""
    if close is None or len(close) < horizon + 60:
        return None
    r = (close.astype(float).shift(-horizon) / close.astype(float) - 1.0).dropna().values
    if len(r) < 40:
        return None
    return {"horizon_days": horizon, "p10_pct": round(float(np.percentile(r, 10)) * 100, 1),
            "median_pct": round(float(np.median(r)) * 100, 1), "p90_pct": round(float(np.percentile(r, 90)) * 100, 1),
            "observations": int(len(r))}


def describe_evidence(ev: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Plain-language lines for the historical study, including what it can't tell you."""
    if not ev or not ev.get("pattern") or not ev["pattern"].get("n"):
        return None
    pat, any_day, h = ev["pattern"], ev["any_day"], ev["horizon_days"]
    lines = [
        f"In {pat['n']:,} past cases across {ev['stocks_with_events']} small/mid-cap stocks ({ev['period']} of history), a stock "
        f"at least {ev['cheap_pct']:.0f}% below its 52-week high with signs of turning gained a median {pat['median_pct']:+.1f}% "
        f"over the next {h} trading days and was up {pat['pct_positive']:.0f}% of the time, versus {any_day['median_pct']:+.1f}% "
        f"and {any_day['pct_positive']:.0f}% for an average stock on an average day.",
    ]
    e_any, e_cheap, verdict = ev.get("edge_vs_any_day"), ev.get("edge_vs_cheap_only"), ev.get("verdict")
    if verdict == "edge":
        lines.append("That beat both an average day and simply being cheap, at 95% confidence.")
    elif verdict == "cheapness_only":
        lines.append(f"The edge over an average day is statistically reliable ({_pts(e_any['low_pct'])} to {_pts(e_any['high_pct'])} "
                     f"points, 95% interval), but it comes from the stock being cheap: the turning signals added no reliable "
                     f"extra ({_pts(e_cheap['low_pct'])} to {_pts(e_cheap['high_pct'])} points).")
    elif verdict == "no_edge":
        lines.append("History does not show a reliable edge over an average day for this pattern.")
    else:
        lines.append("Too few past cases to say whether this pattern has an edge.")
    lines.append(f"The worst 1 in 10 cases lost {abs(pat['p10_pct']):.1f}% or more over that period; "
                 f"the best 1 in 10 gained {pat['p90_pct']:.1f}% or more.")
    return {"verdict": verdict, "lines": lines, "stats": pat, "baseline": any_day, "n": pat["n"],
            "limitations": ev.get("limitations", []), "age_days": ev.get("age_days")}


def build_idea(symbol: str, price: Optional[float], setup_score: Optional[float], reasons: List[str],
               portfolio: Dict[str, Any], config: Dict[str, Any], evidence: Optional[Dict[str, Any]] = None,
               risk_profile: Optional[Dict[str, Any]] = None, min_ticket: float = 5.0,
               min_opportunity: float = 55.0) -> Dict[str, Any]:
    risk = RiskManager(config)
    equity = total_equity(portfolio)
    cash = _num(portfolio.get("buying_power") if portfolio.get("buying_power") is not None else portfolio.get("cash"))
    held = _num(((portfolio.get("holdings") or {}).get(symbol) or {}).get("equity"))
    ev = describe_evidence(evidence)
    favour, concerns = split_reasons(list(reasons))
    idea: Dict[str, Any] = {"symbol": symbol, "price": price, "why": favour, "watch_outs": concerns, "evidence": ev, "amount": 0.0,
                            "approx_shares": 0.0, "funding": None, "risk": None, "weight_after_pct": None,
                            "sizing": None, "caveats": [], "caution": None, "headline": ""}
    if not price or price <= 0 or setup_score is None or equity <= 0:
        idea["headline"] = f"Not enough information to size a position in {symbol}."
        return idea

    conviction = max(0.0, min(1.0, setup_score / 100.0))
    cap_dollars = equity * risk.max_position_pct / 100.0
    target = risk.position_size(equity, conviction)                       # cap x conviction
    amount = max(0.0, min(target, cap_dollars) - held)
    idea["sizing"] = (f"{risk.max_position_pct:.0f}% position cap = ${cap_dollars:,.2f} at your ${equity:,.2f} portfolio, "
                      f"scaled by setup score {setup_score:.0f}/100 = ${target:,.2f} target"
                      + (f", minus ${held:,.2f} you already hold" if held else ""))
    if amount < min_ticket:
        idea["headline"] = (f"Not sized: at your current account size the suggested amount (${amount:,.2f}) is under the "
                            f"${min_ticket:,.0f} minimum purchase." if held < target else
                            f"Not sized: you already hold about the target amount of {symbol}.")
        return idea

    r = risk.min_cash_pct / 100.0
    deposit = max(0.0, (amount + r * equity - cash) / (1.0 - r))         # keep the cash reserve after buying
    stop = risk.stop_loss_price(price)
    worst = ev["stats"]["p10_pct"] if ev else None
    idea.update({
        "amount": round(amount, 2), "approx_shares": round(amount / price, 4), "conviction": round(conviction, 2),
        "funding": {"cash_now": round(cash, 2), "deposit_needed": round(deposit, 2), "reserve_pct": risk.min_cash_pct},
        "weight_after_pct": round((held + amount) / (equity + deposit) * 100, 1),
        "risk": {"stop_loss_price": round(stop, 2), "stop_loss_pct": risk.stop_loss_pct,
                 "max_loss_if_stopped": round(amount * risk.stop_loss_pct / 100.0, 2),
                 "stock_21d": risk_profile,
                 "pattern_worst_10pct_loss": round(amount * abs(worst) / 100.0, 2) if worst is not None else None},
    })
    if setup_score >= min_opportunity:
        idea["headline"] = f"Worth considering about ${amount:,.0f} of {symbol} (about {amount / price:.3f} shares), if you choose to."
    else:
        # A cheap-and-newsworthy stock whose price setup hasn't come together: don't oversell it.
        idea["headline"] = (f"Not a strong setup yet (setup score {setup_score:.0f}, your bar is {min_opportunity:.0f}). If you still want "
                            f"exposure, about ${amount:,.0f} of {symbol} ({amount / price:.3f} shares) would be a starter size.")
        idea["watch_outs"].insert(0, f"Setup score {setup_score:.0f}/100 is below your {min_opportunity:.0f} bar.")
    if ev is None or ev["verdict"] in ("no_edge", "insufficient"):
        idea["caution"] = "History does not support an edge for this pattern, so treat this as something to research, not a signal."
    elif ev["verdict"] == "cheapness_only":
        idea["caution"] = "The historical edge comes from the stock being cheap, not from the turning signals, and it is flattered by survivorship bias."
    idea["caveats"] = list(ev["limitations"]) if ev else []
    idea["caveats"].append("Advisory only: this app never places orders and none of this is financial advice.")
    return idea


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
