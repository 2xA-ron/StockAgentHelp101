"""
TradeAdvisor

Applies risk rules to analysis output and portfolio state and returns advice
(BUY / SELL / HOLD plus a reason).  Advisory only: it never places orders.
"""

from typing import Dict, Any, Optional
from src.robinhood_reader import RobinhoodReader
from src.analysis.peak_tracker import PeakEquityTracker
from src.analysis.risk_manager import RiskManager
from src.portfolio_source import total_equity


class TradeAdvisor:
    def __init__(self, config: Dict[str, Any] = None, peak_tracker: Optional[PeakEquityTracker] = None):
        self.config = config or {}
        self.risk = RiskManager(self.config)
        self.rh = RobinhoodReader()
        self.peak_tracker = peak_tracker

    @staticmethod
    def portfolio_equity(portfolio: Dict[str, Any]) -> float:
        return total_equity(portfolio)

    def evaluate_trade(self, symbol: str, analysis: Dict[str, Any], portfolio: Dict[str, Any]) -> Dict[str, Any]:
        """Decide whether to buy, sell, or hold based on analysis and risk rules."""
        equity = self.portfolio_equity(portfolio)
        # Compare against the persisted high-water mark; with no tracker there is no
        # peak to compare to, so the drawdown guard cannot fire (and we say so).
        peak = self.peak_tracker.update(equity) if self.peak_tracker else equity
        if self.risk.portfolio_risk_report(equity, peak).get("halt_trading"):
            return {"action": "HOLD", "reason": "max drawdown exceeded"}

        score = analysis.get("score")
        recommendation = analysis.get("recommendation", "HOLD")
        if score is None or recommendation in ("UNKNOWN", "ERROR"):
            return {"action": "HOLD", "reason": "analysis unavailable; no advice given"}
        volatility = analysis.get("financial_data", {}).get("volatility_annual_pct", 20)

        # Adjust position by volatility
        vol_adj = self.risk.volatility_adjustment(volatility)
        cash = float(portfolio.get("buying_power") or portfolio.get("cash") or 0)
        position_usd = min(
            self.risk.position_size(equity, score) * vol_adj,
            self.risk.spendable_cash(cash, equity),  # never advise dipping into the cash reserve
        )

        # Fetch current holdings
        holdings = portfolio.get("holdings", {})
        current_position = holdings.get(symbol, {}).get("quantity", 0)

        if recommendation == "BUY" and position_usd > 0:
            quote = self.rh.get_quote(symbol)
            price = float(quote[0].get("last_trade_price")) if quote else analysis.get("financial_data", {}).get("current_price", 0)
            if price:
                shares = position_usd / price
                return {
                    "action": "BUY",
                    "shares": round(shares, 6),
                    "estimated_cost": round(shares * price, 2),
                    "reason": f"score={score:.3f}, vol_adj={vol_adj:.3f}",
                }

        if recommendation == "SELL" and current_position > 0:
            return {"action": "SELL", "shares": current_position, "reason": "sell signal"}

        return {"action": "HOLD", "reason": "no actionable signal"}
