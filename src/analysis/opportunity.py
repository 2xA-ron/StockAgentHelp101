"""
OpportunityAnalyzer

Answers: "is this stock cheap, and is it starting to turn up?"  It combines
valuation, technical timing, and growth catalysts into an opportunity score
(0-100) plus a verdict with human-readable reasons, then validates the setup
with a historical backtest and a per-symbol spike-probability model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import pandas as pd

from src.analysis.indicators import (
    rsi, macd, sma, bollinger, pct_from_high, pct_from_low, volume_ratio,
)
from src.analysis.spike_predictor import SpikePredictor


class OpportunityAnalyzer:
    def __init__(self, use_ml: bool = True):
        self.use_ml = use_ml
        self.spike = SpikePredictor()

    # ------------------------------------------------------------- data fetch
    def get_history(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        import yfinance as yf  # type: ignore
        return yf.Ticker(symbol).history(period=period)

    # ------------------------------------------------------------- signals
    def compute_signals(self, hist: pd.DataFrame, financial: Optional[Dict] = None) -> Dict[str, Any]:
        financial = financial or {}
        if hist is None or hist.empty or len(hist) < 30:
            return {"status": "insufficient_history", "opportunity_score": None, "verdict": "NO DATA"}

        close = hist["Close"]
        volume = hist["Volume"] if "Volume" in hist.columns else pd.Series(1.0, index=close.index)

        last = float(close.iloc[-1])
        rsi_now = float(rsi(close).iloc[-1])
        md, ms, mh = macd(close)
        macd_hist_now = float(mh.iloc[-1])
        cross_up = bool(float(md.iloc[-1]) > float(ms.iloc[-1]) and float(md.iloc[-2]) <= float(ms.iloc[-2]))
        ma50 = float(sma(close, 50).iloc[-1])
        ma200 = float(sma(close, 200).iloc[-1])
        upper, _mid, lower = bollinger(close)
        band_width = float(upper.iloc[-1] - lower.iloc[-1])
        pct_b = (last - float(lower.iloc[-1])) / band_width if band_width else 0.5
        off_high = float(pct_from_high(close).iloc[-1])
        off_low = float(pct_from_low(close).iloc[-1])
        vol_ratio = float(volume_ratio(volume).iloc[-1])
        price_vs_ma200 = (last / ma200 - 1.0) * 100 if ma200 else 0.0

        reasons: List[str] = []
        val_score, val_block = self._valuation(financial, off_high, price_vs_ma200, reasons)
        tim_score, tim_block = self._timing(
            rsi_now, macd_hist_now, cross_up, vol_ratio, last, float(close.iloc[-2]), ma50, reasons
        )
        cat_score, cat_block = self._catalyst(financial, reasons)

        score = round(min(100.0, val_score + tim_score + cat_score), 1)
        verdict = self._verdict(score)

        return {
            "status": "ok",
            "latest_price": round(last, 2),
            "opportunity_score": score,
            "verdict": verdict,
            "reasons": reasons,
            "valuation": {
                "off_52w_high_pct": round(off_high, 2),
                "off_52w_low_pct": round(off_low, 2),
                "price_vs_200d_ma_pct": round(price_vs_ma200, 2),
                **val_block,
            },
            "technical": {
                "rsi_14": round(rsi_now, 2),
                "macd_hist": round(macd_hist_now, 4),
                "macd_bullish_cross": cross_up,
                "above_50d_ma": bool(last > ma50),
                "volume_ratio": round(vol_ratio, 2),
                "bollinger_pct_b": round(pct_b, 2),
                **tim_block,
            },
            "catalyst": cat_block,
        }

    # ------------------------------------------------------------- verdict
    @staticmethod
    def _verdict(score: float) -> str:
        if score >= 70:
            return "STRONG SETUP"
        if score >= 55:
            return "SETUP"
        if score >= 40:
            return "NEUTRAL"
        if score >= 25:
            return "WEAK"
        return "AVOID / OVERBOUGHT"

    # ------------------------------------------------------------- full run
    def analyze(self, symbol: str, financial: Optional[Dict] = None, hist: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """`hist` lets a caller that already downloaded the price history pass it in instead of fetching it again."""
        if hist is None:
            try:
                hist = self.get_history(symbol, "2y")
            except Exception as e:  # pragma: no cover - network dependent
                return {"symbol": symbol, "status": "unavailable", "error": str(e)}

        result = self.compute_signals(hist, financial)
        result["symbol"] = symbol

        if self.use_ml and result.get("status") == "ok":
            try:
                train_report = self.spike.train(hist)
                result["spike_model"] = train_report
                result["spike"] = self.spike.predict()
            except Exception as e:  # pragma: no cover
                result["spike"] = {"status": "error", "error": str(e)}

        result["backtest"] = self.backtest_from_history(hist)
        return result

    def backtest_from_history(self, hist: pd.DataFrame, horizon: int = 21, rsi_buy: float = 40.0) -> Dict[str, Any]:
        """Empirically evaluate: buy when RSI < rsi_buy AND MACD crosses up."""
        close = hist["Close"]
        if len(close) < 60:
            return {"status": "insufficient_history"}

        r = rsi(close)
        md, ms, _mh = macd(close)
        cross_up = (md > ms) & (md.shift(1) <= ms.shift(1))
        buy = (r < rsi_buy) & cross_up

        fwd = close.shift(-horizon) / close - 1.0
        entries = fwd[buy].dropna()
        buy_hold = float(close.iloc[-1] / close.iloc[0] - 1.0)

        return {
            "status": "ok",
            "signal": f"RSI<{rsi_buy} + MACD bullish cross",
            "horizon_days": horizon,
            "entries": int(len(entries)),
            "hit_rate": round(float((entries > 0).mean()), 4) if len(entries) else None,
            "avg_forward_return": round(float(entries.mean() * 100), 2) if len(entries) else None,
            "buy_and_hold_return": round(buy_hold * 100, 2),
        }

# ------------------------------------------------------------- sub-scorers
    def _valuation(self, financial, off_high, price_vs_ma200, reasons):
        block = {}
        score = 0.0
        if off_high <= -25:
            score += 20
            reasons.append(f"Trading {abs(off_high):.0f}% below 52-week high (deep discount)")
        elif off_high <= -15:
            score += 16
            reasons.append(f"{abs(off_high):.0f}% off 52-week high")
        elif off_high <= -5:
            score += 10
            reasons.append(f"{abs(off_high):.0f}% off 52-week high")
        else:
            reasons.append("Trading near 52-week high")

        pe = financial.get("pe_ratio")
        block["pe_ratio"] = pe
        if pe is not None and pe > 0:
            if pe < 12:
                score += 10
                reasons.append(f"Cheap P/E {pe:.1f}")
            elif pe < 20:
                score += 7
                reasons.append(f"Reasonable P/E {pe:.1f}")
            elif pe > 40:
                score -= 5
                reasons.append(f"Rich P/E {pe:.1f}")
        else:
            reasons.append("No positive P/E (earnings nil or negative)")

        peg = financial.get("peg_ratio")
        block["peg_ratio"] = peg
        if peg is not None and 0 < peg < 1.0:
            score += 5
            reasons.append(f"PEG {peg:.2f} < 1 (undervalued growth)")
        elif peg is not None and peg > 2.0:
            score -= 3
            reasons.append(f"PEG {peg:.2f} > 2 (expensive growth)")

        if price_vs_ma200 < 0:
            score += 5
            reasons.append(f"{price_vs_ma200:.0f}% below 200-day MA")
        return max(0.0, min(40.0, score)), block

    def _timing(self, rsi_now, macd_hist_now, cross_up, vol_ratio, last, prev, ma50, reasons):
        block = {}
        score = 0.0
        if 30 <= rsi_now <= 45:
            score += 12
            reasons.append(f"RSI {rsi_now:.0f} — oversold and firming")
        elif rsi_now < 30:
            score += 10
            reasons.append(f"RSI {rsi_now:.0f} — deeply oversold")
        elif 45 < rsi_now <= 55:
            score += 6
        elif rsi_now > 70:
            score -= 8
            reasons.append(f"RSI {rsi_now:.0f} — overbought (don't chase)")

        if cross_up:
            score += 12
            reasons.append("MACD bullish crossover")
        elif macd_hist_now > 0:
            score += 5
            reasons.append("MACD momentum positive")

        if vol_ratio > 1.5 and last > prev:
            score += 10
            reasons.append(f"Volume {vol_ratio:.1f}x average on an up day (accumulation)")

        if last > ma50:
            score += 6
            reasons.append("Price above 50-day MA (uptrend)")
        else:
            score -= 3
            reasons.append("Price below 50-day MA")
        return max(0.0, min(40.0, score)), block

    def _catalyst(self, financial, reasons):
        block = {}
        score = 0.0
        rg = financial.get("revenue_growth")
        block["revenue_growth"] = rg
        if rg:
            if rg > 0.15:
                score += 8
                reasons.append(f"Strong revenue growth {rg * 100:.0f}%")
            elif rg > 0:
                score += 5
                reasons.append(f"Revenue growth {rg * 100:.0f}%")

        eg = financial.get("earnings_growth")
        block["earnings_growth"] = eg
        if eg:
            if eg > 0.15:
                score += 6
                reasons.append(f"Strong earnings growth {eg * 100:.0f}%")
            elif eg > 0:
                score += 4
                reasons.append(f"Earnings growth {eg * 100:.0f}%")

        pm = financial.get("profit_margins")
        block["profit_margins"] = pm
        if pm and pm > 0.15:
            score += 4
            reasons.append(f"Healthy profit margin {pm * 100:.0f}%")
        return max(0.0, min(20.0, score)), block