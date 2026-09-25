"""
Tests for technical indicators and the opportunity signal scorer.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.analysis.indicators import rsi, macd, sma, bollinger, volume_ratio, pct_from_high
from src.analysis.opportunity import OpportunityAnalyzer


def up_series(n=300):
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.Series(100 + np.arange(n) * 0.5, index=idx)


class TestIndicators(unittest.TestCase):
    def test_sma_matches_manual(self):
        s = up_series()
        self.assertAlmostEqual(sma(s, 10).iloc[-1], s.iloc[-10:].mean(), places=1)

    def test_rsi_bounds(self):
        s = up_series()
        r = rsi(s).dropna()
        self.assertTrue((r >= 0).all() and (r <= 100).all())

    def test_rsi_uptrend_is_high(self):
        s = up_series()
        self.assertGreater(rsi(s).iloc[-1], 90)

    def test_macd_positive_after_reversal(self):
        n = 200
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        price = np.concatenate([np.linspace(100, 50, n // 2), np.linspace(50, 120, n // 2)])
        s = pd.Series(price, index=idx)
        md, ms, _mh = macd(s)
        self.assertGreater(md.iloc[-1], ms.iloc[-1])

    def test_bollinger_ordering(self):
        s = up_series()
        upper, _mid, lower = bollinger(s)
        valid = upper.dropna().index
        self.assertTrue((upper.loc[valid] > lower.loc[valid]).all())

    def test_volume_ratio(self):
        n = 100
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        v = pd.Series(np.full(n, 1000.0), index=idx)
        v.iloc[-1] = 5000
        # rolling 20-mean includes the surge itself: (19*1000 + 5000)/20 = 1200
        self.assertAlmostEqual(volume_ratio(v).iloc[-1], 5000 / 1200, places=2)

    def test_pct_from_high_at_peak_is_zero(self):
        s = up_series()
        self.assertAlmostEqual(pct_from_high(s).iloc[-1], 0.0, places=1)


class TestOpportunityScorer(unittest.TestCase):
    def test_compute_signals_returns_score_and_reasons(self):
        n = 300
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        close = np.concatenate([np.linspace(100, 60, 200), np.linspace(60, 75, 100)])
        df = pd.DataFrame({
            "Close": close,
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Volume": np.full(n, 1000.0),
        }, index=idx)

        oa = OpportunityAnalyzer(use_ml=False)
        res = oa.compute_signals(df)
        self.assertIn("opportunity_score", res)
        self.assertIn("verdict", res)
        self.assertIn("reasons", res)
        self.assertTrue(0 <= res["opportunity_score"] <= 100)

    def test_backtest_shape(self):
        n = 300
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        close = 100 + np.arange(n) * 0.5
        df = pd.DataFrame({"Close": close, "Volume": np.full(n, 1000.0)}, index=idx)
        oa = OpportunityAnalyzer(use_ml=False)
        bt = oa.backtest_from_history(df)
        self.assertIn("hit_rate", bt)


if __name__ == "__main__":
    unittest.main()