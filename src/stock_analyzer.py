"""
StockAnalyzer

Orchestrates the full analysis: financial data + price/valuation setup + news
sentiment, computing an investment score and a recommendation.  An optional
"Linux lens" (analysis.linux_lens in config.yaml, off by default) adds
Linux-ecosystem signals.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import json
from typing import Any, Dict, Optional

import pandas as pd

from src.linux_contributor_analyzer import LinuxContributorAnalyzer, source_available
from src.financial_analyzer import FinancialAnalyzer
from src.analysis.risk_manager import RiskManager
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.data_collection.news_sentiment_collector import NewsSentimentCollector
from src.data_collection.company_profile import get_profile
from src.analysis.opportunity import OpportunityAnalyzer
from src.data_collection.innovation_collector import InnovationCollector
from src.data_collection.news_sentiment_collector import news_query
from src.results import AnalysisResult, Verdict
from src.analysis import return_model


class StockAnalyzer:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.innovation_enabled = bool((self.config.get("analysis") or {}).get("innovation", True))
        self.innovation = InnovationCollector() if self.innovation_enabled else None
        self.linux_lens = bool((self.config.get("analysis") or {}).get("linux_lens", False))
        # The Linux collectors (GitHub, kernel, patents) are only constructed when the lens is on.
        self.contribution_analyzer = LinuxContributorAnalyzer(self.config) if self.linux_lens else None
        self.financial_analyzer = FinancialAnalyzer(self.config)
        self.risk_manager = RiskManager(self.config)
        self.sentiment = SentimentAnalyzer()
        self.news = NewsSentimentCollector()
        self.opportunity = OpportunityAnalyzer()

    def analyze_company(self, symbol: str) -> Dict[str, Any]:
        """Run full analysis for a ticker.  Returns verdict UNKNOWN (not a neutral HOLD) if there is nothing
        trustworthy to score, and ERROR if the lookup itself failed."""
        try:
            financial_data = self.financial_analyzer.get_data(symbol)
        except Exception as exc:
            return AnalysisResult(
                symbol, Verdict.ERROR, error=f"could not fetch data for {symbol}: {exc}",
                details=self._empty_details(),
            ).to_dict()

        linux_data: Dict[str, Any] = {}
        if self.linux_lens:
            profile = get_profile(
                symbol,
                company_name=financial_data.get("company_name"),
                website=financial_data.get("website"),
            )
            linux_data = self.contribution_analyzer.get_data(
                financial_data.get("company_name") or symbol, profile=profile
            )

        name = financial_data.get("company_name")

        # Everything below needs only the symbol and company name, and each is a separate network call, so they run
        # side by side (the total is the slowest one, not the sum).  Price history is downloaded once and shared by the
        # setup analysis, the return model and the volume outlook, which used to fetch it three times.
        def news_part():
            return self.news.get_sentiment_summary(news_query(symbol, name))

        def price_part():
            try:
                hist = self.opportunity.get_history(symbol, "2y")
            except Exception as exc:  # pragma: no cover - network dependent
                return {"status": "unavailable", "error": str(exc)}, None, None
            try:
                opp = self.opportunity.analyze(symbol, financial_data, hist=hist)
            except Exception as exc:  # pragma: no cover - network dependent
                opp = {"status": "unavailable", "error": str(exc)}
            return opp, self._ml_view(symbol, hist), self._volume_view(symbol, hist)

        def innovation_part():
            if not self.innovation_enabled:
                return None
            try:
                return self.innovation.get(symbol, name)
            except Exception as exc:  # pragma: no cover - network dependent
                return {"status": "unavailable", "score": None, "error": str(exc)}

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_news, f_price, f_inn = pool.submit(news_part), pool.submit(price_part), pool.submit(innovation_part)
            news_summary, (opportunity, ml, volume), innovation = f_news.result(), f_price.result(), f_inn.result()

        sentiment = {
            "news": news_summary,
            "average_polarity": round(news_summary.get("average_sentiment") or 0.0, 4),
        }
        setup = opportunity.get("opportunity_score") if opportunity.get("status") == "ok" else None

        score, score_basis = self.score_breakdown(
            financial_data, linux_data, sentiment, None if setup is None else setup / 100.0, innovation
        )
        verdict = self._recommendation_from_score(score)
        position_size = self._suggest_position_size(score, financial_data)

        error = None
        if verdict is Verdict.UNKNOWN:
            error = "not enough data to assess this symbol (no usable financial metrics; is the ticker valid?)"
        return AnalysisResult(symbol, verdict, score, score_basis, list(opportunity.get("reasons") or []),
                              error=error, details={
            "company_name": financial_data.get("company_name"),
            "suggested_position_size_usd": position_size,
            "expected_return_prediction": ml["excess_pct"] / 100 if ml else None,   # vs the average stock, over ml["horizon_days"]
            "ml_status": ml["verdict"] if ml else "untrained",
            "ml": ml,
            "volume_outlook": volume,
            "sentiment": sentiment,
            "financial_data": financial_data,
            "innovation": innovation,
            "linux_lens": self.linux_lens,
            "linux_data": linux_data,
            "data_source_status": self._source_report(financial_data, linux_data, news_summary, innovation),
            "opportunity": opportunity,
        }).to_dict()

    def _volume_view(self, symbol: str, hist=None) -> Optional[Dict[str, Any]]:
        try:
            from src.analysis import volume_watch
            if hist is None:
                hist = self.opportunity.get_history(symbol, "6mo")
            return volume_watch.volume_outlook(hist["Volume"], volume_watch.next_earnings_date(symbol))
        except Exception:  # pragma: no cover - network dependent
            return None

    def _ml_view(self, symbol: str, hist=None) -> Optional[Dict[str, Any]]:
        """The validated return model's view of `symbol` (relative to the average stock), or None."""
        try:
            if hist is None:
                hist = self.opportunity.get_history(symbol, "2y")
            return return_model.predict_summary(hist["Close"], hist["Volume"])
        except Exception:
            return None

    @staticmethod
    def _empty_details() -> Dict[str, Any]:
        return {"company_name": None, "suggested_position_size_usd": None, "expected_return_prediction": None,
                "ml_status": "untrained", "ml": None, "sentiment": None, "financial_data": {}, "linux_lens": False, "linux_data": {},
                "data_source_status": {}, "innovation": None, "opportunity": None}

    def _source_report(self, financial: Dict, linux: Dict, news: Dict, innovation: Optional[Dict] = None) -> Dict[str, Any]:
        report = {
            "financial": "ok" if financial.get("symbol") else "unavailable",
            "sec_edgar": (financial.get("sec_filings") or {}).get("status", "unavailable"),
            "news": news.get("status"),
        }
        if innovation is not None:
            report["innovation"] = innovation.get("status")
        if self.linux_lens:
            report.update({
                "github": (linux.get("github_activity") or {}).get("status"),
                "linux_kernel": (linux.get("kernel_contributions") or {}).get("status"),
                "patents": (linux.get("patent_filings") or {}).get("status"),
                "stackoverflow": (linux.get("stackoverflow") or {}).get("status"),
            })
        return report

    def calculate_investment_score(
        self,
        financial_data: Dict[str, Any],
        linux_data: Dict[str, Any],
        sentiment: Optional[Dict[str, Any]] = None,
        setup_score: Optional[float] = None,
        innovation: Optional[Dict[str, Any]] = None,
    ) -> Optional[float]:
        """Combine financial, setup, innovation, (optionally Linux) and sentiment into a 0.0-1.0 score.
        None if there is nothing but sentiment to go on."""
        return self.score_breakdown(financial_data, linux_data, sentiment, setup_score, innovation)[0]

    def score_breakdown(
        self,
        financial_data: Dict[str, Any],
        linux_data: Dict[str, Any],
        sentiment: Optional[Dict[str, Any]] = None,
        setup_score: Optional[float] = None,
        innovation: Optional[Dict[str, Any]] = None,
    ) -> tuple:
        """Return (score, basis).  Components whose data sources failed are dropped and the remaining
        weights renormalised, so a failed source is never scored as a zero.  `basis` says what was used."""
        weights = {
            "financial": 0.45, "setup": 0.30, "innovation": 0.10, "linux_contribution": 0.15, "market_position": 0.10,
            **((self.config.get("analysis") or {}).get("weights") or {}),
        }

        financial_score = self._score_financial(financial_data)     # None when there are no usable metrics
        sentiment_score = 0.5 + ((sentiment or {}).get("average_polarity") or 0.0) / 2
        sentiment_score = max(0.0, min(1.0, sentiment_score))
        if sentiment_score < 0.3 and financial_score is not None:
            financial_score *= 0.8

        components = {}
        if financial_score is not None:
            components["financial"] = (weights["financial"], financial_score)
        expected = {"financial", "setup"}
        if setup_score is not None:
            components["setup"] = (weights["setup"], max(0.0, min(1.0, setup_score)))
        not_applicable = []
        if innovation is not None:
            status = innovation.get("status")
            if status == "not_applicable":       # e.g. a bank: neither scored nor "missing"
                not_applicable.append("innovation")
            else:
                expected.add("innovation")
                if status == "ok" and innovation.get("score") is not None:
                    components["innovation"] = (weights["innovation"], innovation["score"])
        if self.linux_lens:                      # Linux components exist only when the lens is on
            expected |= {"linux_contribution", "market_position"}
            linux_score = self._score_linux(linux_data)
            if linux_score is not None:
                components["linux_contribution"] = (weights["linux_contribution"], linux_score)
            market = linux_data.get("market_position") or {}
            if market.get("ecosystem_relevance_score") is not None:
                components["market_position"] = (weights["market_position"], market["ecosystem_relevance_score"])

        total_weight = sum(w for w, _ in components.values())
        if not total_weight:                       # sentiment alone is not enough to call anything
            return None, {"used": [], "missing": sorted(expected), "not_applicable": not_applicable}
        blended = sum(w * v for w, v in components.values()) / total_weight
        score = max(0.0, min(1.0, blended * 0.9 + sentiment_score * 0.1))
        basis = {
            "used": sorted(components),
            "missing": sorted(expected - set(components)),
            "not_applicable": not_applicable,
        }
        return score, basis

    def _score_financial(self, data: Dict[str, Any]) -> Optional[float]:
        """0-1 from the fundamentals we have; None if we have none (not a neutral 0.5)."""
        if not any(data.get(k) is not None for k in ("pe_ratio", "revenue_growth", "return_on_equity", "debt_to_equity")):
            return None
        score = 0.5
        pe = data.get("pe_ratio")
        if pe and pe > 0:
            score += min(0.2, max(-0.2, (25 - pe) / 100))
        growth = data.get("revenue_growth")
        if growth:
            score += min(0.2, max(-0.2, growth * 0.5))
        roe = data.get("return_on_equity")
        if roe:
            score += min(0.15, max(-0.15, roe * 0.3))
        debt = data.get("debt_to_equity")
        if debt:
            score -= min(0.15, max(-0.15, debt / 200))
        return max(0.0, min(1.0, score))

    def _score_linux(self, data: Dict[str, Any]) -> Optional[float]:
        """0-1 Linux-contribution score over the sources that responded; None if none did."""
        kernel = data.get("kernel_contributions") or {}
        github = data.get("github_activity") or {}
        patents = data.get("patent_filings") or {}

        parts = []  # (weight, signal)
        if source_available(kernel):
            parts.append((0.35, min(1.0, (kernel.get("commits_last_12m") or 0) / 5000.0)))
        if source_available(github):
            parts.append((0.35, min(1.0, (github.get("recent_commits") or 0) / 20000.0)))
            parts.append((0.10, data.get("cloud_linux_score") or 0.0))
        if source_available(patents):
            parts.append((0.20, min(1.0, (patents.get("linux_related_patents") or 0) / 200.0)))

        weight = sum(w for w, _ in parts)
        return sum(w * v for w, v in parts) / weight if weight else None

    def _recommendation_from_score(self, score: Optional[float]) -> Verdict:
        if score is None:
            return Verdict.UNKNOWN
        thresholds = self.config.get("thresholds") or {"buy": 0.75, "sell": 0.25, "hold": 0.50}
        if score >= thresholds["buy"]:
            return Verdict.BUY
        if score <= thresholds["sell"]:
            return Verdict.SELL
        return Verdict.HOLD

    def _suggest_position_size(self, score: Optional[float], financial_data: Dict[str, Any]) -> Optional[float]:
        if score is None:
            return None
        volatility = financial_data.get("volatility_annual_pct") or 20
        adj = self.risk_manager.volatility_adjustment(volatility)
        raw = self.risk_manager.position_size(100_000, score) * adj
        thresholds = self.config.get("thresholds") or {"hold": 0.50}
        if score < thresholds["hold"]:
            return 0.0
        return round(raw, 2)

    def screener(self, symbols: Optional[list] = None) -> Dict[str, Any]:
        """Rank a watchlist by opportunity score (best setups first)."""
        resolved_symbols: list = symbols if symbols is not None else (
            self.config.get("watchlist") or ["NVDA", "INTC", "IBM", "MSFT", "GOOGL", "AMZN", "META", "TSLA"]
        )
        entries = []
        for sym in resolved_symbols:
            try:
                entries.append(self._summarize(self.analyze_company(sym)))
            except Exception as exc:  # pragma: no cover - network dependent
                entries.append({"symbol": sym, "error": str(exc)})
        return {
            "screened": len(resolved_symbols),
            "ranked": self.rank_screener(entries),
            "errors": [e for e in entries if "error" in e],
        }

    @staticmethod
    def rank_screener(entries: list) -> list:
        return sorted(entries, key=lambda e: (
            e.get("opportunity_score") if e.get("opportunity_score") is not None else -1,
            e.get("spike_probability") if e.get("spike_probability") is not None else -1,
        ), reverse=True)

    @staticmethod
    def _summarize(result: Dict[str, Any]) -> Dict[str, Any]:
        opp = result.get("opportunity") or {}
        spike = opp.get("spike") or {}
        return {
            "symbol": result.get("symbol"),
            "opportunity_score": opp.get("opportunity_score"),
            "verdict": opp.get("verdict"),
            "spike_probability": spike.get("spike_probability"),
            "expected_move_pct": spike.get("expected_move_pct"),
            "investment_score": result.get("score"),
            "recommendation": result.get("recommendation"),
            "top_reasons": (opp.get("reasons") or [])[:3],
        }

    def scout(
        self,
        limit: int = 10,
        max_market_cap: float = 10_000_000_000,
        min_off_high_pct: float = 15.0,
        universe: Optional[list] = None,
    ) -> Dict[str, Any]:
        """
        Scan a broad small/mid-cap universe for "underdog" setups: stocks
        trading well off their 52-week high with a technical/valuation
        opportunity score that suggests renewed demand may be building.

        Lighter than `screener()` -- it skips the news pipeline (expensive
        across hundreds of symbols) and scores purely
        off price action + fundamentals via OpportunityAnalyzer.
        """
        if universe is None:
            from src.data_collection.universe import get_small_mid_cap_universe
            universe = get_small_mid_cap_universe()

        candidates = []
        errors = []
        for sym in universe:
            try:
                financial = self.financial_analyzer.get_data(sym)
                market_cap = financial.get("market_cap")
                if market_cap and market_cap > max_market_cap:
                    continue  # not an "underdog" by size

                result = self.opportunity.analyze(sym, financial)
                if result.get("status") != "ok":
                    continue

                off_high = (result.get("valuation") or {}).get("off_52w_high_pct")
                if off_high is None or off_high > -min_off_high_pct:
                    continue  # not enough of a pullback to call it an underdog

                spike = result.get("spike") or {}
                candidates.append({
                    "symbol": sym,
                    "company_name": financial.get("company_name"),
                    "market_cap": market_cap,
                    "latest_price": result.get("latest_price"),
                    "opportunity_score": result.get("opportunity_score"),
                    "verdict": result.get("verdict"),
                    "spike_probability": spike.get("spike_probability"),
                    "expected_move_pct": spike.get("expected_move_pct"),
                    "off_52w_high_pct": off_high,
                    "reasons": result.get("reasons"),
                })
            except Exception as exc:  # pragma: no cover - network dependent
                errors.append({"symbol": sym, "error": str(exc)})

        ranked = sorted(
            candidates,
            key=lambda c: (
                c.get("opportunity_score") if c.get("opportunity_score") is not None else -1,
                c.get("spike_probability") if c.get("spike_probability") is not None else -1,
            ),
            reverse=True,
        )[:limit]

        return {
            "universe_size": len(universe),
            "candidates_found": len(candidates),
            "picks": ranked,
            "errors": errors[:10],
        }

    _names: Dict[str, Optional[str]] = {}

    def company_name(self, symbol: str) -> Optional[str]:
        """Company name via one light yfinance call, cached; None if it can't be found."""
        symbol = symbol.upper()
        if symbol not in self._names:
            try:
                import yfinance as yf  # type: ignore
                info = yf.Ticker(symbol).info or {}
                self._names[symbol] = info.get("longName") or info.get("shortName")
            except Exception:
                return None                          # don't cache a failure
        return self._names[symbol]

    def news_and_trend(self, symbol: str, company_name: Optional[str] = None) -> Dict[str, Any]:
        """Headlines + a buzz/trend read for a symbol (coverage volume & tone shift)."""
        return self.news.get_news_and_trend(news_query(symbol, company_name or self.company_name(symbol)))

    def chart_data(self, symbol: str, period: str = "1y") -> Dict[str, Any]:
        """OHLC history plus MA50/MA200/RSI for plotting a symbol's trajectory."""
        from src.analysis.indicators import rsi, sma

        hist = self.opportunity.get_history(symbol, period)
        if hist is None or hist.empty:
            return {"status": "no_data", "symbol": symbol}

        def series(s) -> list:
            # NaN (e.g. MA200 before 200 days of history exist) isn't valid JSON --
            # emit None so the response actually serializes.
            return [None if pd.isna(v) else round(float(v), 2) for v in s]

        close = hist["Close"]
        return {
            "status": "ok",
            "symbol": symbol.upper(),
            "dates": [d.strftime("%Y-%m-%d") for d in hist.index],
            "open": series(hist["Open"]),
            "high": series(hist["High"]),
            "low": series(hist["Low"]),
            "close": series(close),
            "volume": hist["Volume"].tolist() if "Volume" in hist.columns else [],
            "ma50": series(sma(close, 50)),
            "ma200": series(sma(close, 200)),
            "rsi_14": series(rsi(close)),
        }

    def signal(self, symbol: str) -> Dict[str, Any]:
        """Return a focused buy-low / spike-setup signal for a symbol."""
        result = self.analyze_company(symbol)
        return {
            "symbol": symbol.upper(),
            "recommendation": result.get("recommendation"),
            "investment_score": result.get("score"),
            "opportunity": result.get("opportunity"),
        }

    @staticmethod
    def _load_config(path: str) -> Dict[str, Any]:
        import yaml  # type: ignore
        from src.demo_data import apply_demo_config
        try:
            with open(path, "r") as f:
                return apply_demo_config(yaml.safe_load(f) or {})
        except FileNotFoundError:
            return apply_demo_config({})


if __name__ == "__main__":
    analyzer = StockAnalyzer()
    result = analyzer.analyze_company("NVDA")
    print(json.dumps(result, indent=2, default=str))