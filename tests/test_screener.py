"""
Tests for the watchlist screener ranking logic (pure functions, no network).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stock_analyzer import StockAnalyzer


class TestScreener(unittest.TestCase):
    def test_rank_sorts_by_opportunity_then_spike(self):
        entries = [
            {"symbol": "A", "opportunity_score": 50, "spike_probability": 0.9},
            {"symbol": "B", "opportunity_score": 80, "spike_probability": 0.1},
            {"symbol": "C", "opportunity_score": 80, "spike_probability": 0.5},
            {"symbol": "ERR", "error": "boom"},
        ]
        ranked = StockAnalyzer.rank_screener(entries)
        self.assertEqual([e["symbol"] for e in ranked], ["C", "B", "A", "ERR"])

    def test_summarize_extracts_fields(self):
        result = {
            "symbol": "NVDA",
            "score": 0.6,
            "recommendation": "BUY",
            "opportunity": {
                "opportunity_score": 72,
                "verdict": "SETUP",
                "reasons": ["a", "b", "c", "d"],
                "spike": {"spike_probability": 0.4, "expected_move_pct": 5.2},
            },
        }
        s = StockAnalyzer._summarize(result)
        self.assertEqual(s["symbol"], "NVDA")
        self.assertEqual(s["verdict"], "SETUP")
        self.assertEqual(s["opportunity_score"], 72)
        self.assertEqual(s["top_reasons"], ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()