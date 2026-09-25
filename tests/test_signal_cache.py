"""Signal cache: the monitor's latest per-symbol signals, shared with the API."""

import time

from src import signal_cache as sc


def test_round_trip_and_freshness(tmp_path):
    path = tmp_path / "s.json"
    sc.save({"AAA": {"opportunity": {"status": "ok", "opportunity_score": 61, "spike_model": {"big": 1}},
                     "news": {"status": "ok", "headlines": list(range(20))}}}, path)
    opp, news = sc.get("AAA", path=path)
    assert opp["opportunity_score"] == 61 and "spike_model" not in opp and len(news["headlines"]) == 5
    assert sc.get("AAA", max_age_minutes=0, path=path) is None          # too old
    assert sc.get("ZZZ", path=path) is None and sc.get("AAA", path=tmp_path / "missing.json") is None


def test_saving_merges_and_keeps_other_symbols(tmp_path):
    path = tmp_path / "s.json"
    sc.save({"AAA": {"opportunity": {"a": 1}, "news": {}}}, path)
    time.sleep(0.01)
    sc.save({"BBB": {"opportunity": {"b": 2}, "news": {}}}, path)
    assert sc.get("AAA", path=path)[0] == {"a": 1} and sc.get("BBB", path=path)[0] == {"b": 2}


def test_corrupt_cache_reads_as_missing(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{oops")
    assert sc.get("AAA", path=path) is None
    sc.save({"AAA": {"opportunity": {}, "news": {}}}, path)              # and can be overwritten
    assert sc.get("AAA", path=path) is not None
