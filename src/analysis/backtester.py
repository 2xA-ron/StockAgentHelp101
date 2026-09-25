"""
Backtester

Simulates the StockAnalyzer strategy against historical price data
and computes performance metrics.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np


class Backtester:
    def __init__(self, analyzer, initial_cash: float = 100_000):
        self.analyzer = analyzer
        self.initial_cash = initial_cash

    def run(self, symbol: str, price_series: pd.Series, rebalance_days: int = 30) -> Dict[str, Any]:
        """
        Backtest a simple strategy: analyze on first day, hold for rebalance_days,
        then re-evaluate.  price_series should have DateTime index and close prices.
        """
        cash = self.initial_cash
        shares = 0.0
        trades: List[Dict[str, Any]] = []
        last_signal = "HOLD"

        for i in range(0, len(price_series), rebalance_days):
            date = price_series.index[i]
            price = price_series.iloc[i]

            try:
                result = self.analyzer.analyze_company(symbol)
                signal = result.get("recommendation", "HOLD")
            except Exception:
                continue

            if signal == "BUY" and last_signal != "BUY":
                # Invest half of available cash
                target_shares = (cash * 0.5) / price
                shares += target_shares
                cash -= target_shares * price
                trades.append({"date": str(date.date()), "action": "BUY", "price": price, "shares": target_shares})
            elif signal == "SELL" and shares > 0:
                cash += shares * price
                trades.append({"date": str(date.date()), "action": "SELL", "price": price, "shares": shares})
                shares = 0.0

            last_signal = signal

        final_price = price_series.iloc[-1]
        final_value = cash + shares * final_price
        total_return = (final_value / self.initial_cash - 1) * 100

        return {
            "symbol": symbol,
            "initial_cash": self.initial_cash,
            "final_value": round(final_value, 2),
            "total_return_pct": round(total_return, 2),
            "trades": trades,
            "num_trades": len(trades),
        }

    @staticmethod
    def generate_sample_prices(start_price: float = 100.0, periods: int = 252) -> pd.Series:
        """Generate a synthetic price series for quick testing."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0005, 0.02, periods)
        prices = start_price * (1 + returns).cumprod()
        dates = pd.date_range(end=pd.Timestamp.today(), periods=periods, freq="B")
        return pd.Series(prices, index=dates)
