#!/usr/bin/env python3
"""
CLI entry point for StockHelpAgent101.

Examples:
    python main.py --symbol NVDA
    python main.py --screen
    python main.py --backtest NVDA
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import StockAnalyzer
from src.analysis.backtester import Backtester


def parse_args():
    parser = argparse.ArgumentParser(description="StockHelpAgent101 CLI")
    parser.add_argument("--symbol", help="Stock ticker symbol to analyze")
    parser.add_argument("--screen", action="store_true", help="Screen the default watchlist")
    parser.add_argument("--backtest", metavar="SYMBOL", help="Run a backtest for a symbol")
    parser.add_argument("--train", action="store_true", help="Train the ML predictor on the watchlist")
    parser.add_argument("--signal", metavar="SYMBOL", help="Get buy-low / spike-setup signals for a symbol")
    parser.add_argument("--screener", action="store_true", help="Rank the watchlist by opportunity score")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.symbol:
        print(f"\nAnalyzing {args.symbol}...\n")
        analyzer = StockAnalyzer()
        result = analyzer.analyze_company(args.symbol)
        print(json.dumps(result, indent=2, default=str))

    elif args.screen:
        _run_screen()

    elif args.backtest:
        _run_backtest(args.backtest)

    elif args.train:
        _run_train()

    elif args.signal:
        _run_signal(args.signal)

    elif args.screener:
        _run_screener()

    else:
        print("Use --symbol, --screen, --backtest, --train, --signal, or --screener. See --help.")


def _run_screen():
    analyzer = StockAnalyzer()
    watchlist = analyzer.config.get("watchlist", [])      # config.yaml (plus the demo overlay in demo mode)
    print(f"\nScreening {len(watchlist)} symbols...\n")
    results = []
    for symbol in watchlist:
        try:
            result = analyzer.analyze_company(symbol)
            results.append(result)
            print(f"{symbol}: {result['recommendation']} (score={result['score']})")
        except Exception as e:
            print(f"{symbol}: ERROR {e}")


def _run_backtest(symbol: str):
    import yfinance as yf  # type: ignore
    print(f"\nBacktesting {symbol}...\n")
    analyzer = StockAnalyzer()
    hist = yf.Ticker(symbol).history(period="2y")
    bt = Backtester(analyzer)
    result = bt.run(symbol, hist["Close"])
    print(json.dumps(result, indent=2, default=str))


def _run_train():
    """Train and validate the return model (downloads ~600 stocks; takes a couple of minutes)."""
    from src.analysis import return_model
    config = StockAnalyzer._load_config("config.yaml")
    ml_cfg = {**return_model.DEFAULTS, **(config.get("ml") or {})}
    print(f"\nTraining the return model on {ml_cfg['period']} of small/mid-cap prices "
          f"({ml_cfg['sample_size']} stocks), then testing it out of sample...\n")
    report = return_model.run_training(config.get("ml") or {})
    print(json.dumps({k: report.get(k) for k in ("status", "verdict", "target", "stocks", "test_start", "test_end",
                                                  "evaluation", "confirmation", "drivers", "limitations")}, indent=2, default=str))



def _run_signal(symbol: str):
    analyzer = StockAnalyzer()
    print(f"\nSignal for {symbol}...\n")
    result = analyzer.signal(symbol)
    print(json.dumps(result, indent=2, default=str))


def _run_screener():
    analyzer = StockAnalyzer()
    report = analyzer.screener()
    ranked = report.get("ranked", [])
    errors = report.get("errors", [])

    print("\n=== WATCHLIST SCANNER (ranked by opportunity score) ===\n")
    print(f"{'#':<3}{'SYMBOL':<8}{'OPP':>6}  {'VERDICT':<18}{'SPIKE':>6}  {'INVEST':>7}  REC")
    print("-" * 62)
    for i, e in enumerate(ranked, 1):
        opp = e.get("opportunity_score")
        spike = e.get("spike_probability")
        invest = e.get("investment_score")
        opp_s = f"{opp:.0f}" if opp is not None else "-"
        spike_s = f"{spike * 100:.0f}%" if spike is not None else "-"
        invest_s = f"{invest:.2f}" if invest is not None else "-"
        print(
            f"{i:<3}{str(e.get('symbol') or '?'):<8}{opp_s:>6}  "
            f"{str(e.get('verdict') or '-'):<18}{spike_s:>6}  "
            f"{invest_s:>7}  {e.get('recommendation') or '-'}"
        )

    print("\nTop reasons:")
    for e in ranked:
        if e.get("top_reasons"):
            print(f"  {e.get('symbol')}: {' | '.join(e['top_reasons'])}")

    if errors:
        print("\nErrors:")
        for err in errors:
            print(f"  {err}")


if __name__ == "__main__":
    main()
