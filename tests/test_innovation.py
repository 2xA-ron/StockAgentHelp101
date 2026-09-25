"""Innovation signal: parsing, scoring, name matching and integration. No network."""

from unittest.mock import patch

import pytest

from src.data_collection import innovation_collector as ic
from src.data_collection.innovation_collector import (
    InnovationCollector, NotFound, annual_series, innovation_score, matching_institutions,
    normalize_name, rd_metrics, research_trend,
)
from src.stock_analyzer import StockAnalyzer


def fact(start, end, val, form="10-K", filed="2026-02-20"):
    return {"start": start, "end": end, "val": val, "form": form, "filed": filed}


def concept(*facts):
    return {"units": {"USD": list(facts)}}


# ---- SEC parsing
def test_annual_series_keeps_only_full_year_10k_facts():
    js = concept(
        fact("2024-01-29", "2025-01-26", 12_900),                    # full year
        fact("2025-01-27", "2025-04-27", 3_000, form="10-Q"),         # quarter
        fact("2025-01-27", "2025-10-26", 9_000),                      # 9-month YTD inside a 10-K
        fact("2025-01-27", "2026-01-25", 18_500),
    )
    assert annual_series(js) == [("2025-01-26", 12_900.0), ("2026-01-25", 18_500.0)]


def test_annual_series_prefers_the_latest_filing_for_a_period():
    js = concept(fact("2024-10-01", "2025-09-27", 100, filed="2025-11-01"), fact("2024-10-01", "2025-09-27", 110, form="10-K/A", filed="2026-01-05"))
    assert annual_series(js) == [("2025-09-27", 110.0)]


def test_rd_metrics_intensity_growth_and_cagr():
    rd = [("2022-12-31", 100.0), ("2023-12-31", 110.0), ("2024-12-31", 121.0), ("2025-12-31", 133.1)]
    rev = [("2025-12-31", 1000.0)]
    m = rd_metrics(rd, rev)
    assert m["rd_intensity_pct"] == 13.31 and m["rd_growth_pct"] == 10.0 and m["rd_cagr_3y_pct"] == 10.0
    assert rd_metrics([], rev) is None
    assert rd_metrics(rd, [])["rd_intensity_pct"] is None            # no revenue -> intensity unknown, not zero


# ---- scoring
def test_score_needs_reported_rd_and_never_comes_from_research_alone():
    assert innovation_score(None, {"trend_pct": 95.0, "papers_last_year": 284}) is None      # the JPM case
    assert innovation_score({"rd_intensity_pct": None, "rd_growth_pct": None}, {"trend_pct": 95.0, "papers_last_year": 900}) is None


def test_score_rises_with_intensity_and_growth_and_stays_in_bounds():
    low = innovation_score({"rd_intensity_pct": 1.0, "rd_growth_pct": -5.0}, None)
    high = innovation_score({"rd_intensity_pct": 25.0, "rd_growth_pct": 60.0}, None)
    assert 0.0 <= low < high <= 1.0 and high == 1.0


def test_small_research_output_is_ignored():
    rd = {"rd_intensity_pct": 10.0, "rd_growth_pct": 10.0}
    assert innovation_score(rd, {"trend_pct": 90.0, "papers_last_year": 10}) == innovation_score(rd, None)


# ---- OpenAlex matching
@pytest.mark.parametrize("a,b", [("NVIDIA Corporation", "Nvidia (United States)"), ("Apple Inc.", "Apple (United States)"),
                                 ("JPMorgan Chase & Co.", "JPMorgan Chase & Co (United States)")])
def test_names_normalise_to_the_same_thing(a, b):
    assert normalize_name(a) == normalize_name(b)


def test_matching_is_strict_and_company_only():
    results = [
        {"display_name": "Apple (United States)", "type": "company", "id": "https://openalex.org/I1"},
        {"display_name": "Apple Hospitality REIT", "type": "company", "id": "https://openalex.org/I2"},
        {"display_name": "Apple", "type": "education", "id": "https://openalex.org/I3"},
        {"display_name": "Pineapple Labs", "type": "company", "id": "https://openalex.org/I4"},
    ]
    assert [m["id"][-2:] for m in matching_institutions("Apple Inc.", results)] == ["I1"]
    assert matching_institutions("", results) == []


def test_research_trend_uses_complete_years_only():
    counts = {2025: 200, 2024: 100, 2023: 60, 2022: 40, 2026: 5}         # 2026 is partial and must be ignored
    assert research_trend(counts, 2026) == {"papers_last_year": 200, "trend_pct": 200.0}
    assert research_trend({2025: 10}, 2026) is None                       # no prior period to compare


# ---- collector, with an injected fetcher
def fake_http(rd=None, revenue=None, tickers=None, openalex=None):
    tickers = tickers or {"0": {"cik_str": 1, "ticker": "AAA", "title": "AAA"}}

    def get(url, params=None):
        if url == ic.TICKERS_URL:
            return tickers
        if "ResearchAndDevelopmentExpense.json" in url and rd is not None:
            return rd
        if "Revenues.json" in url and revenue is not None:
            return revenue
        if "/institutions" in url:
            return openalex or {"results": []}
        raise NotFound(url)
    return get


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, "_CACHE_DIR", tmp_path)
    ic._result_cache.clear()


RD = concept(fact("2024-01-01", "2024-12-31", 100), fact("2025-01-01", "2025-12-31", 130))
REV = concept(fact("2025-01-01", "2025-12-31", 1000))


def test_collector_ok_for_a_company_that_reports_rd():
    r = InnovationCollector(fake_http(RD, REV)).get("AAA", "AAA Inc")
    assert r["status"] == "ok" and r["score"] is not None and r["rd"]["rd_intensity_pct"] == 13.0
    assert r["sources"] == ["sec_edgar"] and any("13.0% of revenue" in x for x in r["reasons"])


def test_company_without_rd_is_not_applicable_not_zero():
    r = InnovationCollector(fake_http(rd=None)).get("AAA", "AAA Inc")
    assert r["status"] == "not_applicable" and r["score"] is None


def test_unknown_ticker_is_not_applicable_and_a_failing_source_is_unavailable():
    unknown = InnovationCollector(fake_http()).get("ZZZ")
    assert unknown["status"] == "not_applicable" and "no SEC 10-K filer" in unknown["reasons"][0]

    def boom(url, params=None):
        raise ConnectionError("network down")
    bad = InnovationCollector(boom).get("AAA")
    assert bad["status"] == "unavailable" and "network down" in bad["error"]
    assert "AAA" not in ic._result_cache                                  # failures are not cached


def test_openalex_failure_does_not_sink_the_edgar_signal():
    base = fake_http(RD, REV)

    def get(url, params=None):
        if "/institutions" in url:
            raise ConnectionError("openalex down")
        return base(url, params)
    r = InnovationCollector(get).get("AAA", "AAA Inc")
    assert r["status"] == "ok" and r["research"] is None


def test_results_are_cached():
    calls = []
    base = fake_http(RD, REV)

    def get(url, params=None):
        calls.append(url)
        return base(url, params)
    c = InnovationCollector(get)
    c.get("AAA", "AAA Inc"); n = len(calls); c.get("AAA", "AAA Inc")
    assert len(calls) == n


# ---- integration with the score
FIN = {"pe_ratio": 20, "revenue_growth": 0.1, "return_on_equity": 0.2}


def test_innovation_is_a_score_component_when_ok():
    a = StockAnalyzer()
    score, basis = a.score_breakdown(FIN, {}, None, 0.5, {"status": "ok", "score": 0.9})
    assert basis["used"] == ["financial", "innovation", "setup"] and basis["missing"] == []
    assert score > a.score_breakdown(FIN, {}, None, 0.5, {"status": "ok", "score": 0.1})[0]


def test_not_applicable_is_neither_scored_nor_missing():
    a = StockAnalyzer()
    score, basis = a.score_breakdown(FIN, {}, None, 0.5, {"status": "not_applicable", "score": None})
    assert basis == {"used": ["financial", "setup"], "missing": [], "not_applicable": ["innovation"]}
    assert score == a.score_breakdown(FIN, {}, None, 0.5, None)[0]        # identical to not having the feature


def test_unavailable_innovation_is_reported_missing():
    basis = StockAnalyzer().score_breakdown(FIN, {}, None, 0.5, {"status": "unavailable", "score": None})[1]
    assert basis["missing"] == ["innovation"]


@pytest.fixture(autouse=True)
def isolate_disk_cache(tmp_path, monkeypatch):
    """The collector keeps results on disk for a week; tests must not read or write the real cache."""
    monkeypatch.setattr(ic, "_DISK_CACHE", tmp_path / "innovation_cache.json")
    ic._result_cache.clear()


def test_result_survives_a_restart_via_the_disk_cache(monkeypatch):
    calls = []
    def edgar(self, symbol):
        calls.append(symbol)
        return {"rd_intensity_pct": 10.0, "rd_growth_pct": 5.0}
    monkeypatch.setattr(ic.InnovationCollector, "_edgar", edgar)
    monkeypatch.setattr(ic.InnovationCollector, "_openalex", lambda self, name: None)
    first = ic.InnovationCollector().get("AAA", "Aaa Inc")
    ic._result_cache.clear()                                     # a restart: memory is empty, disk is not
    second = ic.InnovationCollector().get("AAA", "Aaa Inc")
    assert calls == ["AAA"] and second == first


def test_failed_lookups_are_not_written_to_disk(monkeypatch):
    def boom(self, symbol):
        raise RuntimeError("SEC down")
    monkeypatch.setattr(ic.InnovationCollector, "_edgar", boom)
    assert ic.InnovationCollector().get("BBB", "Bbb")["status"] == "unavailable"
    assert not ic._DISK_CACHE.exists()
