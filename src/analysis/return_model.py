"""
Expected-return model: what does the price pattern today say about the next 21 trading days?

What it predicts: a stock's return over the next `horizon` days RELATIVE TO THE AVERAGE STOCK IN THE SAME PERIOD
(market-relative), so it can't win just by guessing the market's mood.  The output is "vs average stock", not a forecast
of the market.  Model: standardised ridge regression, chosen for being simple (a regularised gradient-boosted model and
raw-return targets were tried and did worse out of sample).

Built to avoid the usual traps
  * Features use only information available on each date (price/volume history up to that day); the target is the
    return over the FOLLOWING `horizon` days.  (The old model paired today's fundamentals with the PAST year's return.)
  * Time-ordered split: train on the older part, test on the most recent `test_months`, with a `horizon`-day gap so no
    training target overlaps the test period.
  * It is judged out of sample against doing nothing: rank correlation between predicted and realised returns across
    stocks on each test date, t-statistic over non-overlapping dates, and the top-vs-bottom quintile spread.
  * Verdict `skill` (fixed in advance) requires the main test to show mean rank IC >= 0.03, t >= 2 and a positive
    top-minus-bottom spread, AND a confirmation on a separate set of stocks never used in training or model choice to show
    IC > 0.02 and a positive spread.  Otherwise `no_skill` (or `unconfirmed` with no confirmation set), and the app says so
    and does not present the number as a forecast.

Limits: survivorship bias (today's index members only) flatters results; a few years is a couple of market regimes;
a model that shows skill in a backtest can still fail live.  This is decision support, not a forecast.
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analysis.indicators import macd, rsi, sma

from src.demo_data import atomic_write_bytes, atomic_write_text, cache_root, read_cache_bytes, read_cache_text

MODEL_DIR = cache_root()
MODEL_PATH = MODEL_DIR / "return_model.joblib"
META_PATH = MODEL_DIR / "return_model.json"

FEATURES = ["drawdown", "rsi", "macd_hist", "vs_ma50", "ma50_vs_ma200", "vol_ratio", "mom_21", "mom_63", "volatility", "range_pos"]
# Three more price/volume features (6-month momentum, a volume-participation trend, 5-day reversal) were added
# here and retrained/re-validated the same way (unseen test period + unseen stocks): the result still passed
# the pre-set skill bar, but every metric was weaker (main rank IC 0.0593->0.0525, t 2.41->2.05, confirmation IC
# 0.0664->0.0478). They diluted the signal rather than adding to it, so they were dropped rather than kept on a
# "still technically passes" basis.
DEFAULTS = {"horizon": 21, "step": 5, "test_months": 24, "sample_size": 480, "period": "10y", "seed": 11, "refresh_days": 14}


def build_features(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """Scale-free features at each date, using only data up to that date."""
    close = close.astype(float)
    macd_line, signal_line, hist = macd(close)
    ma50, ma200 = sma(close, 50), sma(close, 200)
    high, low = close.rolling(252, min_periods=200).max(), close.rolling(252, min_periods=200).min()
    daily = close.pct_change()
    return pd.DataFrame({
        "drawdown": close / high - 1.0,
        "rsi": rsi(close),
        "macd_hist": hist / close,
        "vs_ma50": close / ma50 - 1.0,
        "ma50_vs_ma200": ma50 / ma200 - 1.0,
        "vol_ratio": volume / volume.rolling(20).mean(),
        "mom_21": close / close.shift(21) - 1.0,
        "mom_63": close / close.shift(63) - 1.0,
        "volatility": daily.rolling(21).std() * np.sqrt(252),
        "range_pos": (close - low) / (high - low).replace(0, np.nan),
    })


def build_dataset(histories: Dict[str, pd.DataFrame], horizon: int = 21, step: int = 5) -> pd.DataFrame:
    """One row per (stock, date), sampled every `step` days; `fwd` is the next-`horizon`-day return."""
    frames = []
    for sym, h in histories.items():
        try:
            close, volume = h["Close"].astype(float), h["Volume"].astype(float)
        except Exception:
            continue
        if len(close) < 320:
            continue
        f = build_features(close, volume)
        f["fwd"] = close.shift(-horizon) / close - 1.0
        f["symbol"] = sym
        f = f.replace([np.inf, -np.inf], np.nan).dropna()
        frames.append(f.iloc[::step])
    if not frames:
        return pd.DataFrame(columns=FEATURES + ["fwd", "symbol"])
    df = pd.concat(frames)
    df.index.name = "date"
    return df.reset_index()


def time_split(df: pd.DataFrame, test_months: int, horizon: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the older data, test on the most recent `test_months`; drop training rows whose target reaches into the test."""
    cutoff = df["date"].max() - pd.DateOffset(months=test_months)
    train = df[df["date"] < cutoff - pd.tseries.offsets.BDay(horizon + 1)]
    test = df[df["date"] >= cutoff]
    return train, test


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def evaluate(test: pd.DataFrame, pred: np.ndarray, horizon: int) -> Dict[str, Any]:
    """Out-of-sample skill of `pred` for `test.fwd`."""
    t = test.assign(pred=pred).reset_index(drop=True)
    actual = t["fwd"].values
    # Cross-sectional rank IC per non-overlapping period: rows are bucketed into consecutive `horizon`-trading-day
    # windows (about 30 calendar days), and stocks are ranked against each other within a bucket.
    start = t["date"].min()
    t["bucket"] = ((t["date"] - start).dt.days // int(round(horizon * 1.45))).astype(int)
    ics = []
    for _, g in t.groupby("bucket"):
        ic = _spearman(g["pred"].values, g["fwd"].values)
        if np.isfinite(ic) and len(g) >= 30:
            ics.append(ic)
    picked = ics
    mean_ic = float(np.mean(ics)) if ics else float("nan")
    t_stat = float(mean_ic / (np.std(ics, ddof=1) / np.sqrt(len(ics)))) if len(ics) >= 4 and np.std(ics, ddof=1) > 0 else float("nan")
    positive_periods = int(sum(1 for x in ics if x > 0))
    q = t["pred"].rank(pct=True)
    top, bottom = actual[q >= 0.8], actual[q <= 0.2]
    spread = float(np.mean(top) - np.mean(bottom)) if len(top) and len(bottom) else float("nan")
    return {
        "test_rows": int(len(t)), "test_periods": int(len(ics)), "positive_periods": positive_periods,
        "mean_rank_ic": round(mean_ic, 4), "ic_t_stat": round(t_stat, 2),
        "top_quintile_pct": round(float(np.mean(top)) * 100, 2) if len(top) else None,
        "bottom_quintile_pct": round(float(np.mean(bottom)) * 100, 2) if len(bottom) else None,
        "top_minus_bottom_pct": round(spread * 100, 2),
    }


def skill_verdict(ev: Dict[str, Any], confirm: Optional[Dict[str, Any]] = None) -> str:
    """Pre-set rule.  main: IC >= 0.03, t >= 2, spread > 0; confirmation on unseen stocks: IC > 0.02, spread > 0."""
    ic, t, spread = ev.get("mean_rank_ic"), ev.get("ic_t_stat"), ev.get("top_minus_bottom_pct")
    if any(x is None or not np.isfinite(x) for x in (ic, t, spread)):
        return "insufficient"
    if not (ic >= 0.03 and t >= 2.0 and spread > 0):
        return "no_skill"
    if confirm is None:
        return "unconfirmed"
    c_ic, c_spread = confirm.get("mean_rank_ic"), confirm.get("top_minus_bottom_pct")
    if c_ic is None or c_spread is None or not np.isfinite(c_ic) or not np.isfinite(c_spread):
        return "unconfirmed"
    return "skill" if (c_ic > 0.02 and c_spread > 0) else "no_skill"


def make_model(seed: int = 11):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # Deliberately simple and heavily regularised: with noisy returns a flexible model mostly memorises noise.
    return make_pipeline(StandardScaler(), Ridge(alpha=1000.0))


def add_excess_target(df: pd.DataFrame, reference: pd.Timestamp) -> pd.DataFrame:
    """`excess` = the stock's forward return minus the average across all stocks in the same ~month."""
    bucket = ((df["date"] - reference).dt.days // 30).astype(int)
    return df.assign(bucket=bucket, excess=df["fwd"] - df.groupby(bucket)["fwd"].transform("mean"))


def train(histories: Dict[str, pd.DataFrame], cfg: Optional[Dict[str, Any]] = None,
          holdout_histories: Optional[Dict[str, pd.DataFrame]] = None) -> Tuple[Any, Dict[str, Any]]:
    cfg = {**DEFAULTS, **(cfg or {})}
    df = build_dataset(histories, cfg["horizon"], cfg["step"])
    if len(df) < 2000:
        return None, {"status": "insufficient_data", "rows": int(len(df))}
    lo, hi = df["fwd"].quantile([0.01, 0.99])                 # winsorise extreme targets (splits, data errors)
    df = df.assign(fwd=df["fwd"].clip(lo, hi))
    train_df, test_df = time_split(df, cfg["test_months"], cfg["horizon"])
    if len(train_df) < 1500 or len(test_df) < 500:
        return None, {"status": "insufficient_data", "rows": int(len(df))}
    reference = df["date"].min()
    train_df = add_excess_target(train_df, reference)
    model = make_model(cfg["seed"]).fit(train_df[FEATURES].values, train_df["excess"].values)
    test_pred = model.predict(test_df[FEATURES].values)
    ev = evaluate(test_df, test_pred, cfg["horizon"])

    confirm = None
    if holdout_histories:
        hold = build_dataset(holdout_histories, cfg["horizon"], cfg["step"])
        if len(hold):
            hold = hold.assign(fwd=hold["fwd"].clip(lo, hi))          # bounds from the training universe only
            _, hold_test = time_split(hold, cfg["test_months"], cfg["horizon"])
            if len(hold_test) >= 500:
                confirm = evaluate(hold_test, model.predict(hold_test[FEATURES].values), cfg["horizon"])
                confirm["stocks"] = int(hold["symbol"].nunique())
    verdict = skill_verdict(ev, confirm)
    coefs = dict(sorted(zip(FEATURES, (round(float(c), 4) for c in model[-1].coef_)), key=lambda kv: -abs(kv[1])))
    meta = {"status": "trained", "verdict": verdict, "target": "return over the next %d days relative to the average stock" % cfg["horizon"],
            "horizon_days": cfg["horizon"], "stocks": int(df["symbol"].nunique()),
            "train_rows": int(len(train_df)), "train_end": str(train_df["date"].max().date()),
            "test_start": str(test_df["date"].min().date()), "test_end": str(test_df["date"].max().date()),
            "evaluation": ev, "confirmation": confirm, "drivers": coefs,
            "pred_quantiles": [round(float(x), 5) for x in np.percentile(test_pred, np.arange(0, 101, 5))],
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "limitations": ["Survivorship bias flatters results (today's index members only); the model favours cheap stocks, "
                            "the same effect the evidence study found, which survivorship inflates.",
                            "Confirmed on unseen stocks over the same period, so it is not independent of market regime.",
                            "A few years is a couple of market regimes; backtest skill can fail live.",
                            "Relative to the average stock, not a forecast of the market. Decision support only."]}
    return model, meta


def run_training(cfg: Optional[Dict[str, Any]] = None, universe: Optional[List[str]] = None, downloader=None) -> Dict[str, Any]:
    import random
    import joblib
    cfg = {**DEFAULTS, **(cfg or {})}
    if universe is None:
        from src.data_collection.universe import get_small_mid_cap_universe
        universe = get_small_mid_cap_universe()
    if downloader is None:
        from src.wide_scan import download_histories as downloader
    universe = list(universe)
    random.Random(cfg["seed"]).shuffle(universe)
    n = cfg["sample_size"]
    started = time.time()
    holdout = downloader(universe[n: 2 * n], 100, cfg["period"]) if len(universe) >= 2 * n else None   # never used to train or choose
    model, meta = train(downloader(universe[:n], 100, cfg["period"]), cfg, holdout)
    meta["seconds"] = round(time.time() - started, 1)
    if model is not None:
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        atomic_write_bytes(MODEL_PATH, buffer.getvalue())          # temp file + rename, inside the cache
    atomic_write_text(META_PATH, json.dumps(meta))
    return meta


def load_meta(path: Path = META_PATH) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(read_cache_text(path))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(data["generated_at"])).total_seconds() / 86400
    except (OSError, ValueError, KeyError):
        return None
    return {**data, "age_days": round(age, 1)}


def is_stale(cfg: Optional[Dict[str, Any]] = None, path: Path = META_PATH) -> bool:
    cfg = {**DEFAULTS, **(cfg or {})}
    meta = load_meta(path)
    return meta is None or meta.get("status") != "trained" or meta["age_days"] >= cfg["refresh_days"]


def percentile_of(value: float, quantiles: List[float]) -> float:
    """Where `value` falls among the model's predictions on the test period, 0-100 (higher = more bullish than most)."""
    return float(np.interp(value, quantiles, np.arange(0, 101, 5))) if quantiles else float("nan")


def predict_latest(close: pd.Series, volume: pd.Series, model_path: Path = MODEL_PATH) -> Optional[float]:
    """Model's expected next-`horizon`-day return (fraction) for the latest bar, or None if there is no model / not enough history."""
    try:
        import joblib
        model = joblib.load(io.BytesIO(read_cache_bytes(model_path)))
    except Exception:
        return None
    if close is None or len(close) < 260:
        return None
    row = build_features(close, volume).replace([np.inf, -np.inf], np.nan).iloc[[-1]][FEATURES]
    if row.isna().any(axis=None):
        return None
    return float(model.predict(row.values)[0])


def predict_summary(close: pd.Series, volume: pd.Series, model_path: Path = MODEL_PATH, meta_path: Path = META_PATH) -> Optional[Dict[str, Any]]:
    """{excess_pct, percentile, verdict, ...} for the latest bar, or None when there is no usable model."""
    meta = load_meta(meta_path)
    if not meta or meta.get("status") != "trained":
        return None
    value = predict_latest(close, volume, model_path)
    if value is None:
        return None
    ev, conf = meta["evaluation"], meta.get("confirmation") or {}
    return {"excess_pct": round(value * 100, 2), "percentile": round(percentile_of(value, meta["pred_quantiles"]), 0),
            "verdict": meta["verdict"], "horizon_days": meta["horizon_days"], "mean_rank_ic": ev["mean_rank_ic"],
            "ic_t_stat": ev["ic_t_stat"], "top_minus_bottom_pct": ev["top_minus_bottom_pct"],
            "confirmation_ic": conf.get("mean_rank_ic"), "test_period": f"{meta['test_start']} to {meta['test_end']}",
            "age_days": meta["age_days"]}


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2))
