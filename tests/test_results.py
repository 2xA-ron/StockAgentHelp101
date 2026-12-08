"""Unknown and Error are first-class: never a neutral HOLD, never a fabricated score."""

import json
from unittest.mock import patch

import pytest

from src.execution.advisor import TradeAdvisor
from src.results import AnalysisResult, Status, Verdict
from src.stock_analyzer import StockAnalyzer

FIN = {"symbol": "X", "company_name": "X Corp", "pe_ratio": 20, "revenue_growth": 0.1, "return_on_equity": 0.2}
EMPTY_FIN = {"symbol": "NOTATICKER", "company_name": None, "pe_ratio": None, "revenue_growth": None,
             "return_on_equity": None, "debt_to_equity": None}
NEWS = {"status": "ok", "average_sentiment": 0.1}
OPP_OK = {"status": "ok", "opportunity_score": 60.0, "verdict": "SETUP", "reasons": ["why"]}
INN = {"status": "not_applicable", "score": None, "reasons": []}


def analyze(fin, opp=OPP_OK, fin_error=None):
    # Every external source is local (price history, earnings date, saved model): no market-data service is contacted.
    from tests.test_general_scoring import local_history
    a = StockAnalyzer()
    fetch = patch.object(a.financial_analyzer, "get_data", side_effect=fin_error) if fin_error else \
        patch.object(a.financial_analyzer, "get_data", return_value=fin)
    with fetch, patch.object(a.news, "get_sentiment_summary", return_value=NEWS), \
            patch.object(a.innovation, "get", return_value=INN), \
            patch.object(a.opportunity, "get_history", return_value=local_history()), \
            patch("src.analysis.volume_watch.next_earnings_date", return_value=None), \
            patch("src.stock_analyzer.return_model.predict_summary", return_value=None), \
            patch.object(a.opportunity, "analyze", return_value=opp):
        return a.analyze_company("X")


def test_verdict_and_status_compare_and_serialise_like_plain_strings():
    assert Verdict.BUY == "BUY" and Status.OK == "ok"
    assert json.dumps({"v": Verdict.HOLD, "s": Status.UNAVAILABLE}) == '{"v": "HOLD", "s": "unavailable"}'
    assert [v.is_actionable for v in Verdict] == [True, True, True, False, False]


def test_a_bogus_ticker_is_unknown_not_a_neutral_hold():
    r = analyze(EMPTY_FIN, opp={"status": "unavailable"})
    assert r["recommendation"] == Verdict.UNKNOWN and r["score"] is None
    assert "not enough data" in r["error"]
    assert r["suggested_position_size_usd"] is None


def test_a_lookup_failure_is_error_and_does_not_raise():
    r = analyze(None, fin_error=ValueError("No data returned for symbol X"))
    assert r["recommendation"] == Verdict.ERROR and r["score"] is None and "No data returned" in r["error"]
    assert r["financial_data"] == {} and r["opportunity"] is None      # same keys as a normal result


def test_setup_alone_can_still_score_when_fundamentals_are_missing():
    r = analyze(EMPTY_FIN, opp=OPP_OK)          # price setup is real evidence even without P/E etc.
    assert r["score"] is not None and r["score_basis"]["used"] == ["setup"]
    assert "financial" in r["score_basis"]["missing"]


def test_a_normal_analysis_keeps_the_legacy_shape_and_adds_data_as_of():
    r = analyze(FIN)
    assert r["recommendation"] in ("BUY", "HOLD", "SELL") and r["error"] is None
    assert r["data_as_of"] and r["reasons"] == ["why"]
    for key in ("company_name", "financial_data", "opportunity", "sentiment", "score_basis", "data_source_status"):
        assert key in r


def test_sentiment_alone_never_produces_a_score():
    a = StockAnalyzer()
    assert a.score_breakdown(EMPTY_FIN, {}, {"average_polarity": 1.0}, None) == (
        None, {"used": [], "missing": ["financial", "setup"], "not_applicable": []})
    assert a._recommendation_from_score(None) is Verdict.UNKNOWN
    assert a._suggest_position_size(None, {}) is None


def test_financial_score_is_none_without_metrics_not_neutral():
    a = StockAnalyzer()
    assert a._score_financial(EMPTY_FIN) is None and a._score_financial({"pe_ratio": 20}) is not None


def test_advisor_gives_no_advice_from_an_unassessed_symbol():
    from unittest.mock import patch as p
    with p("src.execution.advisor.RobinhoodReader"):
        advisor = TradeAdvisor({})
    for analysis in ({"score": None, "recommendation": "UNKNOWN"}, {"score": 0.9, "recommendation": "ERROR"}):
        d = advisor.evaluate_trade("X", analysis, {"equity": 1000, "holdings": {}})
        assert d["action"] == "HOLD" and "unavailable" in d["reason"]


def test_analysis_result_dict_matches_what_the_api_consumes():
    d = AnalysisResult("X", Verdict.BUY, 0.81234, {"used": ["financial"]}, ["r"], details={"company_name": "X Corp"}).to_dict()
    assert d["score"] == 0.812 and d["recommendation"] == "BUY" and d["company_name"] == "X Corp" and d["error"] is None
