"""
Technical indicators computed from OHLCV data.

Pure pandas/numpy -- no external indicator library.  Every function returns a
series aligned to the input index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0, 100.0)  # no losses -> RSI 100
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Return (macd_line, signal_line, histogram)."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    """Return (upper, mid, lower) Bollinger Bands."""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def pct_from_high(close: pd.Series, window: int = 252) -> pd.Series:
    """Percent below the rolling maximum (negative = drawdown from high)."""
    roll_max = close.rolling(window, min_periods=1).max()
    return (close / roll_max - 1.0) * 100.0


def pct_from_low(close: pd.Series, window: int = 252) -> pd.Series:
    """Percent above the rolling minimum."""
    roll_min = close.rolling(window, min_periods=1).min()
    return (close / roll_min - 1.0) * 100.0


def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Today's volume / rolling mean volume (surge detector)."""
    m = volume.rolling(window).mean().replace(0.0, np.nan)
    return (volume / m).fillna(1.0)