"""The small/mid-cap universe loader: sends a proper user agent and never silently returns nothing."""

from types import SimpleNamespace

import pytest

from src.data_collection import universe as u

HTML = """<table><tr><th>Symbol</th><th>Security</th></tr>
<tr><td>AAA</td><td>A Corp</td></tr><tr><td>BRK.B</td><td>B Corp</td></tr></table>"""


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(u, "CACHE_PATH", tmp_path / "universe.json")


def fake_get(status=200, seen=None):
    def get(url, headers=None, timeout=None):
        if seen is not None:
            seen.append(headers)
        def raise_for_status():
            if status != 200:
                raise RuntimeError(f"HTTP {status}")
        return SimpleNamespace(text=HTML, status_code=status, raise_for_status=raise_for_status)
    return get


def test_fetches_with_a_descriptive_user_agent_and_normalises_symbols(monkeypatch):
    seen = []
    monkeypatch.setattr(u.requests, "get", fake_get(200, seen))
    assert u.get_small_mid_cap_universe(refresh=True) == ["AAA", "BRK-B"]
    assert all("StockHelpAgent101" in h["User-Agent"] and "@" not in h["User-Agent"] for h in seen)   # no personal details


def test_failure_with_no_cache_raises_instead_of_returning_an_empty_universe(monkeypatch):
    monkeypatch.setattr(u.requests, "get", fake_get(403))
    with pytest.raises(RuntimeError, match="could not load"):
        u.get_small_mid_cap_universe(refresh=True)


def test_failure_falls_back_to_the_stale_cache(monkeypatch):
    monkeypatch.setattr(u.requests, "get", fake_get(200))
    u.get_small_mid_cap_universe(refresh=True)
    monkeypatch.setattr(u.requests, "get", fake_get(403))
    assert u.get_small_mid_cap_universe(refresh=True) == ["AAA", "BRK-B"]
