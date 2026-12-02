"""
PortfolioAdvisor

Turns an opportunity-analyzer verdict into a concrete, portfolio-aware
suggestion: how many shares to buy given real cash on hand, whether it fits
the max-position-size rule, and how it changes your existing exposure to
that symbol.

Advisory only -- this project has no way to place an order.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.analysis.risk_manager import RiskManager
from src.portfolio_source import total_equity


class PortfolioAdvisor:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.risk_manager = RiskManager(config or {})

    def suggest(
        self,
        symbol: str,
        opportunity: Dict[str, Any],
        portfolio: Dict[str, Any],
        latest_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        opportunity: the dict returned by OpportunityAnalyzer.analyze() (needs
            opportunity_score, latest_price, and financial.volatility if present).
        portfolio: the dict returned by RobinhoodReader.get_portfolio()
            (needs buying_power/cash and holdings).
        """
        score_pct = (opportunity.get("opportunity_score") or 0) / 100.0
        price = latest_price or opportunity.get("latest_price")
        if not price:
            return {"status": "no_price", "symbol": symbol}

        buying_power = _to_float(portfolio.get("buying_power") or portfolio.get("cash") or 0)
        portfolio_value = total_equity(portfolio) or buying_power

        existing = (portfolio.get("holdings") or {}).get(symbol, {})
        existing_value = _to_float(existing.get("equity")) if existing else 0.0

        max_position_dollars = portfolio_value * (self.risk_manager.max_position_pct / 100)
        target_dollars = min(max_position_dollars, self.risk_manager.position_size(portfolio_value, score_pct))
        room_left = max(0.0, target_dollars - existing_value)
        spendable = self.risk_manager.spendable_cash(buying_power, portfolio_value)
        buy_dollars = min(target_dollars, room_left, spendable)

        shares = int(buy_dollars // price) if price > 0 else 0
        actual_dollars = round(shares * price, 2)

        cash_after = buying_power - actual_dollars

        notes = []
        if shares == 0:
            cap_pct = f"{self.risk_manager.max_position_pct:g}%"
            if buying_power < price:
                notes.append("Not enough buying power for even 1 share.")
            elif spendable < price and spendable < min(target_dollars, room_left):
                notes.append(
                    f"Your {self.risk_manager.min_cash_pct}% cash reserve leaves too little to buy 1 share."
                )
            elif existing_value > 0 and existing_value >= max_position_dollars:
                notes.append(f"Already at/above the {cap_pct} max position size (hard cap "
                             f"${max_position_dollars:,.2f}) for {symbol}; no room to add.")
            elif target_dollars <= 0:
                notes.append("Opportunity score too low to warrant a position at current risk settings.")
            elif existing_value > 0 and existing_value >= target_dollars:
                notes.append(f"Already at/above the conviction-based target for {symbol} "
                             f"(${target_dollars:,.2f}: the {cap_pct} cap scaled by the setup score); no room to add.")
            elif room_left > 0:
                notes.append(f"Room left under the conviction-based target (${room_left:,.2f}) is less than the "
                             f"price of one whole share (${price:,.2f}).")
            else:
                notes.append("Opportunity score too low to warrant a position at current risk settings.")
        if existing_value > 0:
            notes.append(f"You already hold ~${existing_value:,.0f} of {symbol}; this adds to that position.")

        return {
            "status": "ok",
            "symbol": symbol,
            "suggested_shares": shares,
            "suggested_dollars": actual_dollars,
            "price_used": price,
            "pct_of_portfolio": round((actual_dollars / portfolio_value) * 100, 2) if portfolio_value else None,
            "max_position_pct_rule": self.risk_manager.max_position_pct,
            "buying_power_before": round(buying_power, 2),
            "buying_power_after": round(cash_after, 2),
            "existing_position_dollars": round(existing_value, 2),
            "stop_loss_price": round(self.risk_manager.stop_loss_price(price), 2),
            "notes": notes,
        }


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
