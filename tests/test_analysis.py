"""
Tests for analysis and execution modules.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis.risk_manager import RiskManager
from src.analysis.backtester import Backtester
from src.analysis.sentiment_analyzer import SentimentAnalyzer


class TestRiskManager(unittest.TestCase):
    def setUp(self):
        self.rm = RiskManager()

    def test_position_size(self):
        size = self.rm.position_size(100_000, 0.8)
        self.assertGreater(size, 0)

    def test_stop_loss(self):
        self.assertTrue(self.rm.should_cut_loss(100, 89, side="long"))
        self.assertFalse(self.rm.should_cut_loss(100, 95, side="long"))

    def test_volatility_adjustment(self):
        self.assertLess(self.rm.volatility_adjustment(40), self.rm.volatility_adjustment(20))


class TestBacktester(unittest.TestCase):
    def test_backtest_runs(self):
        from src import StockAnalyzer
        analyzer = StockAnalyzer()
        bt = Backtester(analyzer)
        prices = Backtester.generate_sample_prices()
        result = bt.run("TEST", prices)
        self.assertIn("total_return_pct", result)



class TestSentimentAnalyzer(unittest.TestCase):
    def test_positive_text(self):
        sa = SentimentAnalyzer()
        result = sa.analyze_text("Linux is growing rapidly in the cloud.")
        self.assertIn("polarity", result)


if __name__ == "__main__":
    unittest.main()
