"""Linux lens scoring: a failed data source is missing, not zero; a real zero still counts."""

from types import SimpleNamespace

import pytest

from src.data_collection.github_collector import GitHubCollector, usable_token
from src.linux_contributor_analyzer import LinuxContributorAnalyzer, source_available
from src.stock_analyzer import StockAnalyzer

DOWN = {"status": "unavailable", "error": "boom"}


def lens_analyzer():
    a = StockAnalyzer()
    a.linux_lens = True          # these tests exercise the optional Linux lens
    return a
FIN = {"pe_ratio": 20, "revenue_growth": 0.1, "return_on_equity": 0.2}


@pytest.mark.parametrize("token", [None, "", "  ", "ghp_your_token_here", "your_token", "YOUR_GITHUB_TOKEN"])
def test_placeholder_tokens_are_not_used(token):
    assert usable_token(token) is None


def test_real_looking_token_is_kept():
    assert usable_token(" ghp_abc123 ") == "ghp_abc123"


def test_placeholder_token_sends_no_authorization_header():
    assert "Authorization" not in GitHubCollector(token="ghp_your_token_here").session.headers


def test_rejected_token_falls_back_to_anonymous_once():
    gh = GitHubCollector(token="ghp_realbutrevoked")
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(dict(gh.session.headers).get("Authorization"))
        ok = len(calls) > 1
        return SimpleNamespace(status_code=200 if ok else 401, text="", json=lambda: {"ok": True}, raise_for_status=lambda: None)

    gh.session.get = fake_get
    assert gh._get("https://api.github.com/x") == {"ok": True}
    assert calls == ["Bearer ghp_realbutrevoked", None]


def test_source_available_distinguishes_failure_from_absence_of_status():
    assert not source_available(DOWN) and not source_available({"status": "error"}) and not source_available(None)
    assert source_available({"status": "ok"}) and source_available({"commits_last_12m": 5})  # no status = trusted


def test_market_position_ignores_failed_sources():
    m = LinuxContributorAnalyzer().get_market_position(DOWN, DOWN, DOWN)
    assert m["ecosystem_relevance_score"] is None and m["status"] == "unavailable"

    only_kernel = LinuxContributorAnalyzer().get_market_position(DOWN, {"status": "ok", "commits_last_12m": 5000}, DOWN)
    assert only_kernel["ecosystem_relevance_score"] == 1.0   # not diluted by the two failed sources
    assert only_kernel["sources_used"] == 1


def test_real_zero_is_still_a_zero():
    zero = {"status": "ok", "commits_last_12m": 0}
    assert LinuxContributorAnalyzer().get_market_position(DOWN, zero, DOWN)["ecosystem_relevance_score"] == 0.0


def linux(kernel, github, patents, market=None):
    return {"kernel_contributions": kernel, "github_activity": github, "patent_filings": patents,
            "market_position": market or {}, "cloud_linux_score": 0.0}


def test_score_excludes_missing_components_instead_of_zeroing_them():
    a = lens_analyzer()
    missing_score, basis = a.score_breakdown(FIN, linux(DOWN, DOWN, DOWN, {"ecosystem_relevance_score": None}), None, 0.5)
    assert basis["used"] == ["financial", "setup"] and basis["missing"] == ["linux_contribution", "market_position"]

    real_zero = {"status": "ok", "commits_last_12m": 0, "recent_commits": 0, "linux_related_patents": 0}
    zero_score, zero_basis = a.score_breakdown(FIN, linux(real_zero, real_zero, real_zero, {"ecosystem_relevance_score": 0.0}), None, 0.5)
    assert zero_basis["missing"] == []
    assert missing_score > zero_score          # "couldn't look" must not be punished like "looked and found nothing"


def test_partial_sources_are_renormalised():
    a = lens_analyzer()
    only_kernel = linux({"status": "ok", "commits_last_12m": 5000}, DOWN, DOWN)
    assert a._score_linux(only_kernel) == pytest.approx(1.0)
    assert a._score_linux(linux(DOWN, DOWN, DOWN)) is None


def test_score_always_within_bounds():
    a = lens_analyzer()
    big = {"status": "ok", "commits_last_12m": 10**7, "recent_commits": 10**7, "linux_related_patents": 10**5}
    for lx in (linux(big, big, big, {"ecosystem_relevance_score": 1.0}), linux(DOWN, DOWN, DOWN)):
        assert 0.0 <= a.calculate_investment_score(FIN, lx) <= 1.0
