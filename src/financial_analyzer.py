"""
FinancialAnalyzer

Fetches financial metrics from yfinance and enriches them with real SEC EDGAR
filing metadata (CIK, company name, recent filing forms).
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import pandas as pd

from src.data_collection.sec_edgar_collector import SECEdgarCollector


class FinancialAnalyzer:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.sec = SECEdgarCollector()

    def get_data(self, symbol: str) -> Dict[str, Any]:
        """Retrieve financial data for a ticker, enriched with SEC EDGAR data."""
        import yfinance as yf  # type: ignore

        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
        if not info:
            raise ValueError(f"No data returned for symbol {symbol}")

        hist = ticker.history(period="1y")
        price_metrics = self._calculate_price_metrics(hist) if not hist.empty else {}

        data: Dict[str, Any] = {
            "symbol": symbol,
            "company_name": info.get("longName"),
            "website": info.get("website"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "price_to_book": info.get("priceToBook"),
            "debt_to_equity": info.get("debtToEquity"),
            "return_on_equity": info.get("returnOnEquity"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "profit_margins": info.get("profitMargins"),
            "current_price": info.get("currentPrice"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            **price_metrics,
        }

        # Enrich with real SEC EDGAR filings (non-fatal if unavailable).
        data["sec_filings"] = self._sec_summary(symbol)
        return data

    def _sec_summary(self, symbol: str) -> Dict[str, Any]:
        try:
            summary = self.sec.get_financial_summary(symbol)
            recent = summary.get("recent_filings") or {}
            return {
                "cik": summary.get("cik"),
                "company_name": summary.get("company_name"),
                "recent_forms": list(recent.get("form") or [])[:5],
                "recent_filing_dates": list(recent.get("filingDate") or [])[:5],
                "source": summary.get("source"),
                "status": "ok",
            }
        except Exception as e:  # pragma: no cover - network dependent
            return {"status": "unavailable", "error": str(e)}

    def _calculate_price_metrics(self, hist: pd.DataFrame) -> Dict[str, Any]:
        close = hist["Close"]
        returns = close.pct_change().dropna()
        return {
            "one_year_return_pct": round((close.iloc[-1] / close.iloc[0] - 1) * 100, 2),
            "volatility_annual_pct": round(returns.std() * (252 ** 0.5) * 100, 2),
            "avg_daily_volume": int(hist["Volume"].mean()),
        }


if __name__ == "__main__":
    fa = FinancialAnalyzer()
    print(fa.get_data("NVDA"))