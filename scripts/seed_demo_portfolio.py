#!/usr/bin/env python3
"""Seed a small, synthetic demo portfolio for the public demo branch.

Safe to run any time: it overwrites .cache/manual_portfolio.json with fictional
holdings so the dashboard has something to show without a real Robinhood account.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import demo_data, portfolio_source


def main() -> None:
    demo = demo_data.demo_portfolio()
    saved = portfolio_source.save_manual(cash=demo["cash"], holdings=demo["holdings"])
    print(f"Seeded demo portfolio: {len(saved['holdings'])} holdings, ${saved['cash']:.2f} cash")
    print(f"-> {portfolio_source.manual_path()}")


if __name__ == "__main__":
    main()
