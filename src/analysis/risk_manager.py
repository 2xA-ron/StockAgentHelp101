"""
RiskManager

Implements position sizing, stop-loss, diversification, drawdown, and
volatility-based adjustments.
"""

from typing import Dict, Any
import numpy as np


KNOWN_RISK_KEYS = {
    "max_position_size_percent",
    "stop_loss_percent",
    "max_drawdown_percent",
    "min_cash_reserve_percent",
}


class RiskManager:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.risk = self.config.get("risk_management", {})
        unknown = set(self.risk) - KNOWN_RISK_KEYS
        if unknown:
            # A misspelled key used to be ignored silently, leaving a hard-coded default in force.
            raise ValueError(
                f"Unknown risk_management config key(s): {sorted(unknown)}; "
                f"expected a subset of {sorted(KNOWN_RISK_KEYS)}"
            )
        self.max_position_pct = self.risk.get("max_position_size_percent", 5.0)
        self.stop_loss_pct = self.risk.get("stop_loss_percent", 10.0)
        self.max_drawdown_pct = self.risk.get("max_drawdown_percent", 15.0)
        self.min_cash_pct = self.risk.get("min_cash_reserve_percent", 10.0)

    def position_size(self, portfolio_value: float, confidence: float) -> float:
        """Return a dollar position size based on confidence (0-1) and max allocation."""
        max_position = portfolio_value * (self.max_position_pct / 100)
        confidence = max(0.0, min(1.0, confidence))  # a score outside 0-1 must not breach the cap
        return max_position * confidence

    def spendable_cash(self, cash: float, portfolio_value: float) -> float:
        """Cash available for a new buy after keeping the minimum cash reserve."""
        return max(0.0, cash - portfolio_value * (self.min_cash_pct / 100))

    def stop_loss_price(self, entry_price: float, side: str = "long") -> float:
        """Return the stop-loss price for a position."""
        if side == "long":
            return entry_price * (1 - self.stop_loss_pct / 100)
        return entry_price * (1 + self.stop_loss_pct / 100)

    def should_cut_loss(self, entry_price: float, current_price: float, side: str = "long") -> bool:
        if side == "long":
            return (current_price / entry_price - 1) * 100 <= -self.stop_loss_pct
        return (current_price / entry_price - 1) * 100 >= self.stop_loss_pct

    def volatility_adjustment(self, volatility_annual_pct: float) -> float:
        """Reduce exposure as volatility rises."""
        if volatility_annual_pct <= 0:
            return 1.0
        # Scale factor: target 1.0 at 20% vol, 0.5 at 40% vol
        factor = 20.0 / volatility_annual_pct
        return max(0.25, min(1.0, factor))

    def portfolio_risk_report(self, portfolio_value: float, peak_value: float) -> Dict[str, Any]:
        # No peak yet (0 or negative) means no measurable drawdown; a value above
        # the peak is a new high, not a negative drawdown.
        if peak_value <= 0:
            drawdown = 0.0
        else:
            drawdown = max(0.0, (peak_value - portfolio_value) / peak_value)
        return {
            "drawdown_pct": round(drawdown * 100, 2),
            "max_allowed_drawdown_pct": self.max_drawdown_pct,
            "halt_trading": drawdown * 100 >= self.max_drawdown_pct,
            "min_cash_reserve": round(portfolio_value * (self.min_cash_pct / 100), 2),
        }
