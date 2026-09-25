"""Coverage measurement from publication dates (no network)."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest

from src.data_collection.news_sentiment_collector import (
    NewsSentimentCollector, buzz_score, coverage_stats, parse_time,
)

NOW = datetime(2026, 9, 21, 18, 0, tzinfo=timezone.utc)


def feed(per_day, tone=0.0, today_tone=None):
    """Headlines: per_day[0] in the last 24h, per_day[1] the day before, ..."""
    items = []
    for day, n in enumerate(per_day):
        for i in range(n):
            t = NOW - timedelta(days=day, hours=1 + (i * 20 / max(n, 1)) % 20)
            items.append({"published_at": format_datetime(t),
                          "sentiment": today_tone if (day < 2 and today_tone is not None) else tone})
    return items


def test_parses_rss_and_iso_timestamps():
    assert parse_time("Mon, 21 Sep 2026 12:00:00 GMT") == datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)
    assert parse_time("2026-09-21T12:00:00Z") == datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)
    assert parse_time("not a date") is None and parse_time(None) is None


def test_a_surge_is_measured_against_a_normal_day():
    st = coverage_stats(feed([35, 8, 11, 2, 1, 0, 0]), NOW)      # NVDA-like: 35 today, a handful before
    assert st["articles_24h"] == 35
    assert st["baseline_per_day"] == 7.0 and st["coverage_ratio"] == 5.0        # (8+11+2)/3 full days before today


def test_a_normal_day_scores_neutral_and_a_surge_scores_high():
    quiet = coverage_stats(feed([4, 4, 4, 4, 4, 4, 4]), NOW)
    assert quiet["coverage_ratio"] == pytest.approx(1.0, abs=0.3) and 45 <= buzz_score(quiet) <= 55
    surge = coverage_stats(feed([40, 4, 4, 4, 4, 4, 4]), NOW)
    assert buzz_score(surge) > 75


def test_a_quiet_day_reads_as_cooling_for_a_normally_busy_stock():
    assert buzz_score(coverage_stats(feed([1, 8, 8, 8, 8, 8, 8]), NOW)) < 45


def test_zero_headlines_is_normal_for_a_low_coverage_stock_not_cooling():
    st = coverage_stats(feed([0] + [1] * 24), NOW)              # ~1 a day for weeks; nothing today is unremarkable
    assert st["baseline_per_day"] == 1.0 and st["articles_24h"] == 0
    assert buzz_score(st) == 50.0


def test_tiny_counts_do_not_count_as_a_surge():
    st = coverage_stats(feed([3, 0, 1, 0, 0, 1, 0, 6]), NOW)      # 3 vs ~0.3/day is noise, not a surge
    assert st["articles_24h"] < 5 and buzz_score(st) <= 50


def test_positive_tone_shift_adds_to_the_score():
    flat = coverage_stats(feed([10, 4, 4, 4, 4, 4, 4], tone=0.0), NOW)
    warming = coverage_stats(feed([10, 4, 4, 4, 4, 4, 4], tone=0.0, today_tone=0.3), NOW)
    assert warming["recent_tone"] > warming["older_tone"] and buzz_score(warming) > buzz_score(flat)


def test_unknown_when_the_dates_cannot_support_a_comparison():
    assert coverage_stats(feed([3, 2]), NOW) is None                              # too few items
    assert coverage_stats(feed([60, 30]), NOW) is None                            # busy feed reaching back < 3 days
    assert coverage_stats([{"published_at": None, "sentiment": 0.0}] * 30, NOW) is None   # undated
    assert coverage_stats(feed([9, 8, 7, 6]), NOW)["baseline_days"] >= 2          # 4 days back is enough


def test_future_dated_items_are_ignored():
    items = feed([10, 4, 4, 4, 4, 4, 4]) + [{"published_at": format_datetime(NOW + timedelta(days=3)), "sentiment": 1.0}] * 20
    assert coverage_stats(items, NOW)["articles_24h"] == 10


def test_collector_reports_tone_only_and_unknown_volume_when_undated():
    c = NewsSentimentCollector()
    undated = [{"title": f"Great results {i}", "published_at": None} for i in range(30)]
    c.fetch_headlines = lambda q, n=30: undated
    d = c.get_news_and_trend("X stock")
    assert d["method"] == "tone_only" and d["volume_shift"] is None and d["coverage_ratio"] is None
    assert 0 <= d["buzz_score"] <= 100


def test_collector_uses_publication_dates_when_available(monkeypatch):
    # get_news_and_trend() measures "the last 24 hours" against the real clock, so build the feed around the real time
    monkeypatch.setitem(globals(), "NOW", datetime.now(timezone.utc))
    c = NewsSentimentCollector()
    items = [{**h, "title": "Company wins big contract"} for h in feed([30, 4, 4, 4, 4, 4, 4])]
    c.fetch_headlines = lambda q, n=30: items
    d = c.get_news_and_trend("X stock")
    assert d["method"] == "publication_dates" and d["articles_24h"] == 30 and d["volume_shift"] > 20
    assert d["trend"] == "HEATING UP"
