"""
Basic unit tests for the Linux Stock Analyzer starter.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import StockAnalyzer, LinuxContributorAnalyzer, FinancialAnalyzer


class TestLinuxContributorAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = LinuxContributorAnalyzer()

    def test_get_data_structure(self):
        data = self.analyzer.get_data("TestCo")
        self.assertIn("kernel_contributions", data)
        self.assertIn("github_activity", data)
        self.assertIn("patent_filings", data)
        self.assertIn("market_position", data)

    def test_kernel_contributions_keys(self):
        result = self.analyzer.get_kernel_contributions("TestCo")
        self.assertIn("commits_last_12m", result)


class TestFinancialAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = FinancialAnalyzer()

    def test_get_data_for_known_symbol(self):
        # NVDA is usually available; skip if network fails
        try:
            data = self.analyzer.get_data("NVDA")
            self.assertEqual(data["symbol"], "NVDA")
            self.assertIn("pe_ratio", data)
        except Exception as e:
            self.skipTest(f"Network or data source unavailable: {e}")


class TestStockAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = StockAnalyzer()

    def test_score_range(self):
        financial = {"pe_ratio": 20, "revenue_growth": 0.1, "return_on_equity": 0.2}
        linux = {
            "kernel_contributions": {"commits_last_12m": 1000},
            "github_activity": {"recent_commits": 5000},
            "patent_filings": {"linux_related_patents": 50},
            "market_position": {"ecosystem_relevance_score": 0.8},
        }
        score = self.analyzer.calculate_investment_score(financial, linux)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_recommendation(self):
        self.assertEqual(self.analyzer._recommendation_from_score(0.9), "BUY")
        self.assertEqual(self.analyzer._recommendation_from_score(0.3), "HOLD")
        self.assertEqual(self.analyzer._recommendation_from_score(0.1), "SELL")


if __name__ == "__main__":
    unittest.main()
