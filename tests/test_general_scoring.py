"""General mode (Linux lens off, the default): no Linux data is collected or scored."""

from unittest.mock import patch

import pytest

from src.stock_analyzer import StockAnalyzer

FIN = {"pe_ratio": 20, "revenue_growth": 0.1, "return_on_equity": 0.2}
LINUX = {"kernel_contributions": {"status": "ok", "commits_last_12m": 5000}, "market_position": {"ecosystem_relevance_score": 1.0}}


def test_lens_is_off_by_default():
    a = StockAnalyzer()
    assert a.linux_lens is False and a.contribution_analyzer is None


def test_linux_data_is_ignored_when_lens_is_off():
    a = StockAnalyzer()
    with_linux, basis = a.score_breakdown(FIN, LINUX, None, 0.6)
    without, _ = a.score_breakdown(FIN, {}, None, 0.6)
    assert with_linux == without
    assert basis == {"used": ["financial", "setup"], "missing": [], "not_applicable": []}


def test_setup_score_moves_the_investment_score():
    a = StockAnalyzer()
    assert a.score_breakdown(FIN, {}, None, 0.9)[0] > a.score_breakdown(FIN, {}, None, 0.1)[0]


def test_missing_setup_is_excluded_not_zeroed():
    a = StockAnalyzer()
    score, basis = a.score_breakdown(FIN, {}, None, None)
    assert basis == {"used": ["financial"], "missing": ["setup"], "not_applicable": []}
    zero_setup, _ = a.score_breakdown(FIN, {}, None, 0.0)
    assert score > zero_setup            # "couldn't compute the setup" is not the same as "setup is terrible"


def test_score_stays_in_bounds():
    a = StockAnalyzer()
    for setup in (None, 0.0, 1.0, 5.0, -3.0):
        assert 0.0 <= a.calculate_investment_score(FIN, {}, {"average_polarity": 1.0}, setup) <= 1.0


def test_analyze_never_touches_the_linux_collectors_when_lens_is_off():
    a = StockAnalyzer()
    news = {"status": "ok", "average_sentiment": 0.2}
    with patch.object(a.financial_analyzer, "get_data", return_value={"symbol": "X", "company_name": "X Corp", **FIN}), \
         patch.object(a.news, "get_sentiment_summary", return_value=news), \
         patch.object(a.opportunity, "analyze", return_value={"status": "ok", "opportunity_score": 60.0, "verdict": "SETUP"}), \
         patch.object(a.innovation, "get", return_value={"status": "not_applicable", "score": None, "reasons": []}):
        result = a.analyze_company("X")
    assert result["linux_lens"] is False and result["linux_data"] == {}
    assert set(result["data_source_status"]) == {"financial", "sec_edgar", "news", "innovation"}
    assert result["score_basis"]["used"] == ["financial", "setup"]
    assert result["sentiment"]["average_polarity"] == 0.2      # real news tone only, no made-up sentence blended in


def test_setup_unavailable_still_produces_a_score_and_says_so():
    a = StockAnalyzer()
    with patch.object(a.financial_analyzer, "get_data", return_value={"symbol": "X", **FIN}), \
         patch.object(a.news, "get_sentiment_summary", return_value={"status": "ok", "average_sentiment": 0.0}), \
         patch.object(a.opportunity, "analyze", side_effect=RuntimeError("yfinance down")), \
         patch.object(a.innovation, "get", return_value={"status": "not_applicable", "score": None, "reasons": []}):
        result = a.analyze_company("X")
    assert result["score_basis"]["missing"] == ["setup"] and 0.0 <= result["score"] <= 1.0
