from datetime import date

import pandas as pd

from src.analysis.volume_watch import days_until, volume_outlook

TODAY = date(2026, 9, 21)


def flat(n=60, v=1_000_000):
    return pd.Series([float(v)] * n)


def test_short_history_is_unknown_not_normal():
    assert volume_outlook(flat(10))["status"] == "insufficient_history"


def test_normal_volume_is_normal():
    assert volume_outlook(flat(), today=TODAY)["level"] == "NORMAL"


def test_surge_today_is_building():
    v = flat(); v.iloc[-1] = 2_200_000
    out = volume_outlook(v, today=TODAY)
    assert out["level"] == "BUILDING" and out["today_ratio"] == 2.2


def test_surge_plus_earnings_is_rising_soon():
    v = flat(); v.iloc[-1] = 3_000_000
    out = volume_outlook(v, next_earnings="2026-09-24", today=TODAY)
    assert out["level"] == "RISING SOON" and out["days_to_earnings"] == 3


def test_far_earnings_ignored():
    assert volume_outlook(flat(), next_earnings="2026-12-01", today=TODAY)["level"] == "NORMAL"


def test_rising_week_detected():
    v = flat(); v.iloc[-10:-5] = 1_100_000; v.iloc[-5:] = 1_600_000
    assert volume_outlook(v, today=TODAY)["level"] == "BUILDING"


def test_quiet():
    v = flat(); v.iloc[-5:] = 500_000
    assert volume_outlook(v, today=TODAY)["level"] == "QUIET"


def test_past_or_bad_date_is_none():
    assert days_until("2026-09-01", TODAY) is None and days_until("garbage", TODAY) is None
