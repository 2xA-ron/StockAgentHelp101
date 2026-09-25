"""Buy ideas: sized from the portfolio (not cash), funding-aware, evidence stated with its limits."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import evidence as ev_mod
from src.analysis.buy_idea import build_idea, describe_evidence, stock_risk_profile

CONFIG = {"risk_management": {"max_position_size_percent": 20.0, "stop_loss_percent": 10.0,
                              "max_drawdown_percent": 15.0, "min_cash_reserve_percent": 10.0}}


def portfolio(cash=0.15, holdings=None):
    return {"cash": str(cash), "buying_power": str(cash), "equity": None, "holdings": holdings or {"AAA": {"equity": "80"}}}


def evidence(verdict="cheapness_only"):
    return {"horizon_days": 21, "cheap_pct": 15.0, "period": "5y", "stocks_with_events": 298, "verdict": verdict, "age_days": 1.0,
            "pattern": {"n": 6263, "median_pct": 1.68, "pct_positive": 55.9, "p10_pct": -13.61, "p90_pct": 17.58},
            "any_day": {"n": 17376, "median_pct": 0.55, "pct_positive": 52.2},
            "edge_vs_any_day": {"low_pct": 0.82, "high_pct": 1.53}, "edge_vs_cheap_only": {"low_pct": -0.02, "high_pct": 0.62},
            "limitations": ["Survivorship bias."]}


def idea(score=60, cash=0.15, ev=None, price=20.0, holdings=None, **kw):
    return build_idea("XYZ", price, score, ["30% below its high"], portfolio(cash, holdings), CONFIG, ev, **kw)


# ---- sizing comes from the portfolio, not the cash
def test_amount_is_sized_from_portfolio_even_with_almost_no_cash():
    i = idea(score=60)                                        # equity 80.15, cap 20% = 16.03, x0.6 = 9.62
    assert i["amount"] == pytest.approx(9.62, abs=0.01) and i["approx_shares"] == pytest.approx(9.62 / 20, abs=0.001)
    assert "Worth considering about $10 of XYZ" in i["headline"]
    assert "cap" in i["sizing"] and "60/100" in i["sizing"]


def test_funding_needed_keeps_the_cash_reserve():
    i = idea(score=60, cash=0.15)
    r = 0.10
    expected = (i["amount"] + r * 80.15 - 0.15) / (1 - r)
    assert i["funding"]["deposit_needed"] == pytest.approx(expected, abs=0.01) and i["funding"]["deposit_needed"] > i["amount"]
    # after adding that deposit, spendable cash covers the purchase
    new_total, new_cash = 80.15 + i["funding"]["deposit_needed"], 0.15 + i["funding"]["deposit_needed"]
    assert new_cash - r * new_total == pytest.approx(i["amount"], abs=0.02)


def test_no_deposit_needed_when_cash_already_covers_it():
    assert idea(score=60, cash=500)["funding"]["deposit_needed"] == 0.0


def test_higher_score_sizes_larger_and_never_exceeds_the_cap():
    assert idea(score=80)["amount"] > idea(score=50)["amount"]
    assert idea(score=100)["amount"] <= 80.15 * 0.20 + 0.01


def test_existing_holding_is_subtracted_and_can_reach_the_target():
    with_held = idea(score=60, holdings={"AAA": {"equity": "70"}, "XYZ": {"equity": "5"}})
    assert with_held["amount"] < idea(score=60, holdings={"AAA": {"equity": "75"}})["amount"] + 0.01
    at_target = idea(score=60, holdings={"AAA": {"equity": "60"}, "XYZ": {"equity": "20"}})
    assert at_target["amount"] == 0.0 and "already hold" in at_target["headline"]


def test_amount_under_the_minimum_purchase_is_not_suggested():
    small = build_idea("XYZ", 20.0, 60, [], {"cash": "1", "buying_power": "1", "equity": None, "holdings": {"A": {"equity": "9"}}},
                       CONFIG, None)                          # equity 10 -> cap 2 x 0.6 = 1.2 < $5
    assert small["amount"] == 0.0 and "minimum purchase" in small["headline"]


def test_missing_price_or_score_is_not_sized():
    for bad in (dict(price=None), dict(score=None), dict(price=0)):
        i = build_idea("XYZ", bad.get("price", 20.0), bad.get("score", 60), [], portfolio(), CONFIG, None)
        assert i["amount"] == 0.0 and "Not enough information" in i["headline"]


# ---- risk
def test_risk_is_stated_in_dollars():
    i = idea(score=60, ev=evidence())
    assert i["risk"]["max_loss_if_stopped"] == pytest.approx(i["amount"] * 0.10, abs=0.01)
    assert i["risk"]["stop_loss_price"] == pytest.approx(18.0)
    assert i["risk"]["pattern_worst_10pct_loss"] == pytest.approx(i["amount"] * 0.1361, abs=0.01)


def test_stock_risk_profile_uses_the_stocks_own_history():
    close = pd.Series(np.linspace(10, 20, 300))
    p = stock_risk_profile(close)
    assert p["p10_pct"] > 0 and p["observations"] > 200 and p["p10_pct"] <= p["median_pct"] <= p["p90_pct"]
    assert stock_risk_profile(pd.Series([1.0] * 30)) is None and stock_risk_profile(None) is None


# ---- evidence wording and honesty
def test_cheapness_only_evidence_is_described_honestly():
    d = describe_evidence(evidence("cheapness_only"))
    text = " ".join(d["lines"])
    assert "6,263 past cases" in text and "298 small/mid-cap stocks" in text and "5y of history" in text
    assert f"{1.68:+.1f}%" in text and f"{0.55:+.1f}%" in text                 # pattern median vs average-day median
    assert "up 56% of the time" in text and "52% for an average stock" in text
    assert "comes from the stock being cheap" in text and "no reliable extra" in text
    assert "worst 1 in 10" in text and "13.6%" in text


def test_verdict_wording_for_each_outcome():
    assert "beat both" in " ".join(describe_evidence(evidence("edge"))["lines"])
    assert "does not show a reliable edge" in " ".join(describe_evidence(evidence("no_edge"))["lines"])
    assert "Too few past cases" in " ".join(describe_evidence(evidence("insufficient"))["lines"])
    assert describe_evidence(None) is None and describe_evidence({"pattern": {"n": 0}}) is None


def test_caution_matches_the_evidence():
    assert "cheap" in idea(ev=evidence("cheapness_only"))["caution"]
    assert "does not support an edge" in idea(ev=evidence("no_edge"))["caution"]
    assert "does not support an edge" in idea(ev=None)["caution"]             # no evidence is not "supported"
    assert idea(ev=evidence("edge"))["caution"] is None


def test_caveats_always_include_limitations_and_the_advisory_note():
    c = idea(ev=evidence())["caveats"]
    assert "Survivorship bias." in c and any("never places orders" in x for x in c)


# ---- the evidence engine
def test_edge_verdicts():
    v = ev_mod.edge_verdict
    assert v({"low_pct": 0.8, "high_pct": 1.5}, {"low_pct": 0.1, "high_pct": 0.6}, 500) == "edge"
    assert v({"low_pct": 0.8, "high_pct": 1.5}, {"low_pct": -0.02, "high_pct": 0.6}, 500) == "cheapness_only"
    assert v({"low_pct": -0.2, "high_pct": 1.0}, {"low_pct": 0.1, "high_pct": 0.6}, 500) == "no_edge"
    assert v(None, None, 500) == "insufficient" and v({"low_pct": 1, "high_pct": 2}, None, 10) == "insufficient"


def test_events_are_de_overlapped_and_need_history():
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 400)), index=idx)
    out = ev_mod.event_returns(close, pd.Series(1e6, index=idx), 21, 15.0, 1)
    assert set(out) == {"pattern", "cheap", "any"} and len(out["any"]) <= 400 // 21 + 1
    assert len(ev_mod.event_returns(close[:100], pd.Series(1e6, index=idx[:100]), 21, 15.0, 1)["pattern"]) == 0


def test_build_evidence_runs_and_reports_limitations():
    rng = np.random.default_rng(3)
    hists = {}
    for k in range(40):
        idx = pd.date_range("2019-01-01", periods=900, freq="B")
        hists[f"S{k}"] = pd.DataFrame({"Close": 50 * np.cumprod(1 + rng.normal(0.0002, 0.025, 900)), "Volume": 1e6}, index=idx)
    out = ev_mod.build_evidence(hists, {"bootstrap": 50})
    assert out["stocks"] == 40 and out["verdict"] in ("edge", "cheapness_only", "no_edge", "insufficient")
    assert any("Survivorship" in x for x in out["limitations"]) and out["any_day"]["n"] > 0


# ---- reasons vs watch-outs, honest headline, formatting
def test_reasons_are_split_into_in_favour_and_watch_outs_and_deduplicated():
    from src.analysis.buy_idea import split_reasons
    favour, concerns = split_reasons([
        "23% below its 52-week high", "news coverage heating up (7 headlines in 24h)", "23% off 52-week high",
        "Cheap P/E 5.7", "Rich P/E 344.6", "PEG 4.35 > 2 (expensive growth)", "Price below 50-day MA", "Cheap P/E 5.7"])
    assert favour == ["23% below its 52-week high", "news coverage heating up (7 headlines in 24h)", "Cheap P/E 5.7"]
    assert concerns == ["Rich P/E 344.6", "PEG 4.35 > 2 (expensive growth)", "Price below 50-day MA"]


def test_a_weak_setup_is_not_oversold_in_the_headline():
    strong, weak = idea(score=64), idea(score=32)
    assert strong["headline"].startswith("Worth considering") and not strong["watch_outs"]
    assert weak["headline"].startswith("Not a strong setup yet") and "starter size" in weak["headline"] and "bar is 55" in weak["headline"]
    assert weak["watch_outs"][0] == "Setup score 32/100 is below your 55 bar."
    assert build_idea("XYZ", 20.0, 40, [], portfolio(), CONFIG, None, min_opportunity=35)["headline"].startswith("Worth considering")


def test_evidence_text_never_prints_negative_zero():
    e = evidence("cheapness_only")
    e["edge_vs_cheap_only"] = {"low_pct": -0.02, "high_pct": 0.62}
    text = " ".join(describe_evidence(e)["lines"])
    assert "-0.0" not in text and "0.0 to +0.6 points" in text
