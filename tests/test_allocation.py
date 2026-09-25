"""Allocation plan: money goes to eligible stocks best-first, within the cap and reserve."""

import pytest

from src.analysis.allocation import Candidate, build_candidate, build_plan, plan

CONFIG = {"risk_management": {"max_position_size_percent": 10.0, "stop_loss_percent": 10.0,
                              "max_drawdown_percent": 15.0, "min_cash_reserve_percent": 10.0}}


def portfolio(cash=100.0, holdings=None):
    return {"cash": str(cash), "buying_power": str(cash), "equity": None, "holdings": holdings or {}}


def cand(symbol, score=70, price=10.0, tone=0.2, held_equity=0.0, blocked=None):
    return Candidate(symbol, score, price, tone, held_equity, held_equity > 0, blocked)


def opp(score=70, price=10.0, status="ok"):
    return {"status": status, "opportunity_score": score, "latest_price": price, "reasons": ["r"]}


def news(recent=0.2, status="ok"):
    return {"status": status, "recent_sentiment": recent}


# ---- eligibility
def test_eligible_when_everything_supports_it():
    assert build_candidate("A", portfolio(), opp(), news(), CONFIG).blocked is None


@pytest.mark.parametrize("o,n,fragment", [
    (opp(score=40), news(), "below your 55"),
    (opp(), news(recent=-0.1), "below your +0.00"),
    (opp(status="unavailable"), news(), "price data unavailable"),
    (opp(), news(status="unavailable"), "news unavailable"),
])
def test_blocked_reasons(o, n, fragment):
    assert fragment in build_candidate("A", portfolio(), o, n, CONFIG).blocked


def test_held_stock_past_stop_loss_is_blocked_even_with_great_setup():
    pf = portfolio(holdings={"A": {"quantity": "5", "equity": "40", "average_buy_price": "10", "price": "8"}})
    c = build_candidate("A", pf, opp(score=90, price=8.0), news(), CONFIG)
    assert "stop-loss" in c.blocked


def test_strongly_negative_news_blocks_a_holding():
    pf = portfolio(holdings={"A": {"quantity": "5", "equity": "50"}})
    assert "strongly negative" in build_candidate("A", pf, opp(), news(recent=-0.5), CONFIG).blocked


# ---- allocation
def test_best_score_gets_money_first_within_cap():
    pf = portfolio(cash=1000)
    out = plan(pf, [cand("LOW", 60), cand("HIGH", 90)], 0, CONFIG)
    assert [a["symbol"] for a in out["allocations"]] == ["HIGH", "LOW"]
    assert out["allocations"][0]["dollars"] == pytest.approx(90.0)      # 10% cap of 1000 x 0.9 conviction
    assert all(a["pct_of_new_total"] <= 10.0 for a in out["allocations"])


def test_cash_reserve_is_never_spent():
    out = plan(portfolio(cash=105), [cand("A", 90)], 0, CONFIG)         # reserve = 10.5, spendable 94.5, cap allows 9.45..
    assert out["cash_after"] >= 105 * 0.10 - 1e-9


def test_held_position_is_topped_up_to_its_target():
    pf = portfolio(cash=900, holdings={"A": {"equity": "20"}})            # total 920, cap 92, target 92*0.7 = 64.4
    out = plan(pf, [cand("A", 70, held_equity=20.0)], 0, CONFIG)
    assert out["allocations"][0]["dollars"] == pytest.approx(44.4, abs=0.01)        # 64.4 - 20 already held
    assert out["allocations"][0]["pct_of_new_total"] == pytest.approx(7.0, abs=0.05)


def test_top_up_smaller_than_min_ticket_is_skipped_not_forced():
    pf = portfolio(cash=900, holdings={"A": {"equity": "60"}})            # target 67.2, only 7.2 short (< $10 ticket)
    out = plan(pf, [cand("A", 70, held_equity=60.0)], 0, CONFIG)
    assert out["allocations"] == [] and out["skipped"] == [{"symbol": "A", "reason": "already at or above its target size"}]


def test_over_target_holding_gets_nothing():
    pf = portfolio(cash=100, holdings={"A": {"equity": "900"}})
    out = plan(pf, [cand("A", 70, held_equity=900.0)], 0, CONFIG)
    assert out["allocations"] == [] and out["skipped"][0]["symbol"] == "A"


def test_blocked_candidates_never_receive_money():
    out = plan(portfolio(cash=1000), [cand("BAD", 99, blocked="news unavailable"), cand("OK", 60)], 0, CONFIG)
    assert [a["symbol"] for a in out["allocations"]] == ["OK"]


def test_deposit_raises_what_can_be_allocated():
    pf = portfolio(cash=50)
    assert plan(pf, [cand("A", 80)], 0, CONFIG)["allocated"] < plan(pf, [cand("A", 80)], 500, CONFIG)["allocated"]


# ---- recommendation
def test_no_candidates_means_no_deposit_suggested():
    out = build_plan(portfolio(cash=50), [cand("A", 30, blocked="setup score 30 is below your 55 threshold")], CONFIG)
    assert out["verdict"] == "no_candidates" and out["recommended_deposit"] is None


def test_act_now_when_existing_cash_already_supports_a_purchase():
    out = build_plan(portfolio(cash=1000), [cand("A", 80)], CONFIG)
    assert out["verdict"] == "act_now" and out["recommended_deposit"] == 0


def test_smallest_workable_deposit_is_recommended():
    out = build_plan(portfolio(cash=60), [cand("A", 80)], CONFIG)        # cap 10% x 60 = 6 < $10 ticket
    assert out["verdict"] == "deposit_suggested"
    rec = out["recommended_deposit"]
    assert next(s for s in out["scenarios"] if s["deposit"] == rec)["allocated"] >= 10
    assert all(s["allocated"] < 10 for s in out["scenarios"] if s["deposit"] < rec)


def test_cap_bottleneck_is_explained():
    out = build_plan(portfolio(cash=60), [cand("A", 80)], CONFIG)
    assert out["notes"] and "cap" in out["notes"][0]


def test_over_weight_holding_reports_deposit_needed_to_fit_cap():
    pf = portfolio(cash=10, holdings={"A": {"equity": "40"}})            # 40 of 50 = 80%; cap 10% -> total 400
    out = build_plan(pf, [cand("A", 30, held_equity=40.0, blocked="x")], CONFIG)
    assert out["cap_fix"]["symbol"] == "A" and out["cap_fix"]["deposit_needed"] == pytest.approx(350.0)


def test_low_deployment_of_the_suggested_deposit_is_called_out():
    out = build_plan(portfolio(cash=60), [cand("A", 80)], CONFIG)         # one stock under a 10% cap can absorb little
    rec = next(s for s in out["scenarios"] if s["deposit"] == out["recommended_deposit"])
    assert rec["deployment_pct"] < 50
    assert any("could be invested" in n and "sit in cash" in n for n in out["notes"])


def test_deployment_pct_is_share_of_deposit_invested():
    out = plan(portfolio(cash=60), [cand("A", 80)], 100, CONFIG)
    assert out["deployment_pct"] == pytest.approx(out["allocated"] / 100 * 100, abs=0.1)
    assert plan(portfolio(cash=60), [cand("A", 80)], 0, CONFIG)["deployment_pct"] is None
