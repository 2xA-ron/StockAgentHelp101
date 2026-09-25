"""
SpikePredictor

A per-symbol model that learns, from a stock's own price history, the
probability that it will "spike" (rise >= spike_threshold) over the next
``horizon`` trading days, using lagged technical features.

Outputs are probabilistic and explicitly labeled with validation accuracy, so
the tool reports *how well* it knows rather than pretending certainty.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.analysis.indicators import rsi, macd, sma, pct_from_high, volume_ratio

FEATURE_COLS = [
    "rsi", "macd_hist", "vol_ratio", "pct_from_ma50",
    "pct_from_ma200", "off_high", "ret5", "ret20",
]


class SpikePredictor:
    def __init__(self, horizon: int = 21, spike_threshold: float = 0.05):
        self.horizon = horizon
        self.spike_threshold = spike_threshold
        self.clf = RandomForestClassifier(
            n_estimators=200, random_state=42, min_samples_leaf=4,
            max_features="sqrt", n_jobs=-1,
        )
        self.reg = RandomForestRegressor(
            n_estimators=200, random_state=42, min_samples_leaf=4,
            max_features="sqrt", n_jobs=-1,
        )
        self.fitted = False
        self.validation: Dict[str, Any] = {}
        self._latest: pd.Series = None

    def build_dataset(self, hist: pd.DataFrame) -> pd.DataFrame:
        """Build lagged feature rows plus forward-return labels."""
        close = hist["Close"]
        volume = hist["Volume"] if "Volume" in hist.columns else pd.Series(1.0, index=close.index)

        md, _ms, mh = macd(close)
        ma50 = sma(close, 50)
        ma200 = sma(close, 200)

        df = pd.DataFrame({
            "rsi": rsi(close),
            "macd_hist": mh,
            "vol_ratio": volume_ratio(volume),
            "pct_from_ma50": close / ma50 - 1.0,
            "pct_from_ma200": close / ma200 - 1.0,
            "off_high": pct_from_high(close),
            "ret5": close.pct_change(5),
            "ret20": close.pct_change(20),
        })
        fwd = close.shift(-self.horizon) / close - 1.0
        df["fwd_return"] = fwd
        df["spike"] = (fwd >= self.spike_threshold).astype(int)
        return df

    def train(self, hist: pd.DataFrame) -> Dict[str, Any]:
        """Fit on the stock's history and report validation accuracy."""
        df = self.build_dataset(hist).dropna()
        if len(df) < 120:
            self.fitted = False
            return {"status": "insufficient_history", "samples": len(df)}

        X = df[FEATURE_COLS].values
        yc = df["spike"].values
        yr = df["fwd_return"].values

        split = int(len(X) * 0.8)
        self.clf.fit(X[:split], yc[:split])
        self.reg.fit(X[:split], yr[:split])

        pred = self.clf.predict(X[split:])
        acc = float((pred == yc[split:]).mean())
        baseline = float(max(yc.mean(), 1.0 - yc.mean()))

        self.fitted = True
        self._latest = df.iloc[-1]
        self.validation = {
            "samples": len(df),
            "validation_samples": len(X) - split,
            "accuracy": round(acc, 4),
            "naive_accuracy": round(baseline, 4),
            "spike_base_rate": round(float(yc.mean()), 4),
        }
        return {"status": "trained", **self.validation}

    def predict(self) -> Dict[str, Any]:
        """Predict the latest setup: P(spike) and expected forward move."""
        if not self.fitted:
            return {
                "status": "untrained",
                "spike_probability": None,
                "expected_move_pct": None,
            }
        x = self._latest[FEATURE_COLS].values.reshape(1, -1)
        proba = float(self.clf.predict_proba(x)[0, 1])
        exp = float(self.reg.predict(x)[0])
        return {
            "status": "ok",
            "spike_probability": round(proba, 4),
            "expected_move_pct": round(exp * 100, 2),
            "horizon_days": self.horizon,
            "spike_threshold_pct": round(self.spike_threshold * 100, 1),
        }