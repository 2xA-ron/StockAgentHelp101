from . import demo_data
demo_data.install_if_demo_mode()  # must run before any yfinance import elsewhere in this package

from .linux_contributor_analyzer import LinuxContributorAnalyzer
from .financial_analyzer import FinancialAnalyzer
from .data_collection import (
    GitHubCollector,
    SECEdgarCollector,
    StackOverflowCollector,
    CloudMarketCollector,
    NewsSentimentCollector,
)
from . import portfolio_source
from .analysis import Backtester, SentimentAnalyzer, RiskManager

# Robinhood is optional; don't fail imports if robin-stocks is not installed.
try:
    from .robinhood_reader import RobinhoodReader
except ImportError:
    RobinhoodReader = None  # type: ignore

try:
    from .stock_analyzer import StockAnalyzer
except ImportError:
    StockAnalyzer = None  # type: ignore

__all__ = [
    "portfolio_source",
    "LinuxContributorAnalyzer",
    "FinancialAnalyzer",
    "RobinhoodReader",
    "StockAnalyzer",
    "GitHubCollector",
    "SECEdgarCollector",
    "StackOverflowCollector",
    "CloudMarketCollector",
    "NewsSentimentCollector",
    "Backtester",
    "SentimentAnalyzer",
    "RiskManager",
]
