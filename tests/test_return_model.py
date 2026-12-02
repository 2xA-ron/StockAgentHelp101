"""Return model: no look-ahead, honest time split, and a verdict that can tell signal from noise. No network."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import return_model as rm

RNG = np.random.default_rng(5)


def prices(n=900, drift=0.0003, vol=0.02, seed=0):
    r = np.random.default_rng(seed).normal(drift, vol, n)
    idx = pd.bdate_range("2019-01-01", periods=n)
    close = pd.Series(50 * np.cumprod(1 + r), index=idx)
    return close, pd.Series(1e6, index=idx)


# ---- no look-ahead
def test_features_at_a_date_do_not_depend_on_later_prices():
    close, volume = prices(600, seed=1)
    full = rm.build_features(close, volume)
    cut = rm.build_features(close.iloc[:400], volume.iloc[:400])
    pd.testing.assert_frame_equal(full.iloc[:400], cut, check_exact=False, atol=1e-12)   # identical: nothing peeks forward


def test_target_is_the_following_return_not_the_past_one():
    close, volume = prices(600, seed=2)
    df = rm.build_dataset({"AAA": pd.DataFrame({"Close": close, "Volume": volume})}, horizon=21, step=1)
    row = df.iloc[10]
    i = close.index.get_loc(row["date"])
    assert row["fwd"] == pytest.approx(close.iloc[i + 21] / close.iloc[i] - 1.0)


def test_short_histories_are_skipped():
    close, volume = prices(200)
    assert rm.build_dataset({"NEW": pd.DataFrame({"Close": close, "Volume": volume})}).empty


def test_time_split_has_no_training_target_reaching_into_the_test_period():
    dates = pd.bdate_range("2020-01-01", periods=1000)
    df = pd.DataFrame({"date": dates, "fwd": 0.0, "symbol": "X", **{f: 0.0 for f in rm.FEATURES}})
    train, test = rm.time_split(df, test_months=12, horizon=21)
    assert train["date"].max() + pd.tseries.offsets.BDay(21) < test["date"].min()
    assert len(train) and len(test) and set(train["date"]).isdisjoint(set(test["date"]))


def test_excess_target_removes_the_market_wide_component():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 3 + ["2024-03-04"] * 3), "fwd": [0.10, 0.12, 0.14, -0.05, -0.03, -0.01]})
    out = rm.add_excess_target(df, pd.Timestamp("2024-01-01"))
    assert out["excess"].round(6).tolist() == [-0.02, 0.0, 0.02, -0.02, 0.0, 0.02]      # each month's average is removed


# ---- evaluation and the verdict
def frame(pred_noise, n_dates=12, per=80, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for d in range(n_dates):
        date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=31 * d)
        actual = r.normal(0, 0.08, per)
        rows.append(pd.DataFrame({"date": date, "fwd": actual, "pred": actual + r.normal(0, pred_noise, per)}))
    df = pd.concat(rows, ignore_index=True)
    return df.drop(columns="pred"), df["pred"].values


def test_a_perfect_predictor_scores_high_and_noise_scores_near_zero():
    test, pred = frame(pred_noise=0.0)
    good = rm.evaluate(test, pred, 21)
    assert good["mean_rank_ic"] > 0.95 and good["top_minus_bottom_pct"] > 0 and good["positive_periods"] == good["test_periods"]
    test, pred = frame(pred_noise=0.0, seed=3)
    noise = rm.evaluate(test, np.random.default_rng(9).normal(size=len(pred)), 21)
    assert abs(noise["mean_rank_ic"]) < 0.15


@pytest.mark.parametrize("ev,confirm,expected", [
    ({"mean_rank_ic": 0.06, "ic_t_stat": 2.4, "top_minus_bottom_pct": 1.8}, {"mean_rank_ic": 0.066, "top_minus_bottom_pct": 1.8}, "skill"),
    ({"mean_rank_ic": 0.06, "ic_t_stat": 2.4, "top_minus_bottom_pct": 1.8}, None, "unconfirmed"),
    ({"mean_rank_ic": 0.06, "ic_t_stat": 2.4, "top_minus_bottom_pct": 1.8}, {"mean_rank_ic": 0.005, "top_minus_bottom_pct": 0.1}, "no_skill"),
    ({"mean_rank_ic": 0.06, "ic_t_stat": 2.4, "top_minus_bottom_pct": 1.8}, {"mean_rank_ic": 0.05, "top_minus_bottom_pct": -0.2}, "no_skill"),
    ({"mean_rank_ic": 0.015, "ic_t_stat": 0.8, "top_minus_bottom_pct": 1.0}, {"mean_rank_ic": 0.07, "top_minus_bottom_pct": 2.0}, "no_skill"),
    ({"mean_rank_ic": 0.06, "ic_t_stat": 1.4, "top_minus_bottom_pct": 1.8}, {"mean_rank_ic": 0.07, "top_minus_bottom_pct": 2.0}, "no_skill"),
    ({"mean_rank_ic": float("nan"), "ic_t_stat": 2.4, "top_minus_bottom_pct": 1.8}, None, "insufficient"),
])
def test_verdict_follows_the_preset_rule(ev, confirm, expected):
    assert rm.skill_verdict(ev, confirm) == expected


# ---- end to end on synthetic data
def world(n_stocks=60, signal=0.0, seed=0):
    """Stocks whose next-month return is partly driven by how far below their high they are (a planted signal)."""
    out = {}
    for k in range(n_stocks):
        r = np.random.default_rng(seed * 1000 + k)
        n = 1500
        rets = r.normal(0.0002, 0.02, n)
        close = np.empty(n); close[0] = 50.0; hi = 50.0
        for t in range(1, n):
            hi = max(hi * 0.9995, close[t - 1])
            dd = close[t - 1] / hi - 1.0
            close[t] = close[t - 1] * (1 + rets[t] + signal * (-dd) / 21.0)     # deeper drawdown -> higher subsequent return
        idx = pd.bdate_range("2018-01-01", periods=n)
        out[f"S{k}"] = pd.DataFrame({"Close": close, "Volume": 1e6}, index=idx)
    return out


def test_it_finds_a_planted_signal_and_rejects_pure_noise():
    cfg = {"test_months": 24, "step": 5}
    _, planted = rm.train(world(signal=0.6, seed=1), cfg, world(signal=0.6, seed=2))
    assert planted["status"] == "trained" and planted["evaluation"]["mean_rank_ic"] > 0.05
    _, noise = rm.train(world(signal=0.0, seed=3), cfg, world(signal=0.0, seed=4))
    assert noise["verdict"] in ("no_skill", "unconfirmed") and noise["verdict"] != "skill"


def test_too_little_data_is_reported_not_faked():
    model, meta = rm.train({"A": pd.DataFrame({"Close": prices(400)[0], "Volume": 1e6})})
    assert model is None and meta["status"] == "insufficient_data"


# ---- persistence, prediction and wording
def test_predict_is_none_without_a_model_or_enough_history(tmp_path):
    close, volume = prices(600)
    assert rm.predict_latest(close, volume, tmp_path / "missing.joblib") is None
    assert rm.predict_summary(close, volume, tmp_path / "m.joblib", tmp_path / "m.json") is None


def test_training_persists_model_to_cache(tmp_path, monkeypatch):
    import joblib
    import json

    model = {"weights": [1.0, 2.0]}
    meta = {"status": "trained", "generated_at": "2025-01-01T00:00:00+00:00"}
    model_path = tmp_path / "return_model.joblib"
    meta_path = tmp_path / "return_model.json"
    monkeypatch.setattr(rm, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(rm, "MODEL_PATH", model_path)
    monkeypatch.setattr(rm, "META_PATH", meta_path)
    monkeypatch.setattr(rm, "train", lambda *_args: (model, dict(meta)))

    result = rm.run_training({"sample_size": 1}, universe=["AAA", "BBB"], downloader=lambda *_args: {})

    assert result["status"] == "trained"
    assert joblib.load(model_path) == model
    assert json.loads(meta_path.read_text())["status"] == "trained"


def test_round_trip_prediction_and_percentile(tmp_path, monkeypatch):
    import joblib, json
    model, meta = rm.train(world(signal=0.6, seed=1), {"test_months": 24, "step": 5}, world(signal=0.6, seed=2))
    joblib.dump(model, tmp_path / "m.joblib")
    (tmp_path / "m.json").write_text(json.dumps(meta))
    close, volume = prices(700, seed=7)
    out = rm.predict_summary(close, volume, tmp_path / "m.joblib", tmp_path / "m.json")
    assert out and 0 <= out["percentile"] <= 100 and out["verdict"] == meta["verdict"] and out["horizon_days"] == 21
    assert rm.percentile_of(-1.0, meta["pred_quantiles"]) == 0.0 and rm.percentile_of(1.0, meta["pred_quantiles"]) == 100.0
