"""Holdings review: ADD only when every condition supports it; risk checks come first."""

import pytest

from src.analysis.holdings_review import review_position
from src.analysis.portfolio_advisor import PortfolioAdvisor

CONFIG = {"risk_management": {"max_position_size_percent": 10.0, "stop_loss_percent": 10.0,
                              "max_drawdown_percent": 15.0, "min_cash_reserve_percent": 10.0}}


def portfolio(qty="10", price="10", cost="9.5", cash="900"):
    equity = float(qty) * float(price)
    return {"cash": cash, "buying_power": cash, "equity": None,
            "holdings": {"AAA": {"quantity": qty, "price": price, "average_buy_price": cost, "equity": f"{equity:.2f}"}}}


def opp(score=70, status="ok", price=10.0):
    return {"status": status, "opportunity_score": score, "latest_price": price}


def news(recent=0.2, status="ok"):
    return {"status": status, "recent_sentiment": recent}


def run(pf, o, n, cfg=None):
    return review_position("AAA", pf, o, n, CONFIG, cfg)


def test_add_when_everything_supports_it():
    r = run(portfolio(qty="5"), opp(), news())          # Target is 70% of the 10% cap; subtract the $50 held.
    target = 950 * (CONFIG["risk_management"]["max_position_size_percent"] / 100) * 0.70
    expected_shares = int(max(0, target - 50) // 10)
    assert r.action == "ADD"
    assert r.add_shares == expected_shares
    assert r.add_dollars == expected_shares * 10
    assert r.weight_pct == 5.3


def test_hold_when_over_position_cap():
    r = run(portfolio(qty="60"), opp(), news())            # 600 of 1500 = 40%
    assert r.action == "HOLD" and any("cap" in x for x in r.reasons)


def test_hold_when_setup_weak():
    r = run(portfolio(), opp(score=30), news())
    assert r.action == "HOLD" and any("setup not compelling" in x for x in r.reasons)


def test_hold_when_news_negative():
    assert run(portfolio(), opp(), news(recent=-0.1)).action == "HOLD"


def test_stop_loss_breach_is_review_even_with_great_setup():
    r = run(portfolio(price="8", cost="10"), opp(price=8.0), news())
    assert r.action == "REVIEW" and r.gain_loss_pct == -20.0


def test_strongly_negative_news_is_review():
    assert run(portfolio(), opp(), news(recent=-0.5)).action == "REVIEW"


def test_missing_data_is_unknown_not_neutral():
    assert run(portfolio(), opp(status="unavailable"), news()).action == "UNKNOWN"
    assert run(portfolio(), opp(), news(status="unavailable")).action == "UNKNOWN"


def test_no_cost_basis_skips_stop_loss_but_still_reviews():
    pf = portfolio(cost=None)
    assert run(pf, opp(), news()).gain_loss_pct is None


def test_never_dips_into_cash_reserve():
    r = run(portfolio(qty="5", cash="60"), opp(), news())   # total 110, reserve 11 -> may spend at most 49
    assert r.add_dollars <= 49


def test_advisor_sizes_against_whole_portfolio_when_equity_is_null():
    pf = portfolio(qty="10", price="10", cash="900")        # equity null -> 1000 total, not $900 cash
    s = PortfolioAdvisor(CONFIG).suggest("ZZZ", opp(score=100), pf)
    assert s["pct_of_portfolio"] <= 10.0
    assert s["suggested_dollars"] <= 100.0                  # 10% of 1000


def test_advisor_addition_is_limited_to_conviction_target_minus_existing_position():
    pf = portfolio(qty="5", price="10", cash="950")
    score = 82
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=score, price=10.0), pf)
    position_target = 1000 * (CONFIG["risk_management"]["max_position_size_percent"] / 100) * (score / 100)
    remaining_target = max(0, position_target - 50)
    expected_shares = int(remaining_target // s["price_used"])

    assert s["suggested_shares"] == expected_shares
    assert s["suggested_dollars"] == round(s["suggested_shares"] * s["price_used"], 2)


def _pf_with_total(held: float, total: float = 1000.0) -> dict:
    """One holding worth `held`, with cash making the whole portfolio exactly `total`."""
    return {"cash": f"{total - held:.2f}", "buying_power": f"{total - held:.2f}", "equity": None,
            "holdings": {"AAA": {"quantity": "1", "price": f"{held:.2f}", "average_buy_price": f"{held:.2f}",
                                 "equity": f"{held:.2f}"}}}


@pytest.mark.parametrize("held_equity_delta", [0.0, 25.0])
def test_advisor_does_not_add_at_or_above_conviction_target(held_equity_delta):
    score = 60
    cap_dollars = 1000 * CONFIG["risk_management"]["max_position_size_percent"] / 100
    target = cap_dollars * score / 100                     # 60.00 for the $1,000 portfolio the fixture builds
    pf = _pf_with_total(held=target + held_equity_delta)
    assert float(pf["cash"]) + float(pf["holdings"]["AAA"]["equity"]) == 1000.0   # the target really is $60.00
    if held_equity_delta == 0:
        assert float(pf["holdings"]["AAA"]["equity"]) == target                  # exactly AT the boundary

    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=score, price=5.0), pf)

    assert s["suggested_shares"] == 0
    assert s["suggested_dollars"] == 0
    assert any("conviction-based target" in note and "no room to add" in note for note in s["notes"])
    assert not any("score too low" in note for note in s["notes"])


def test_advisor_one_cent_below_target_buys_nothing_and_says_a_whole_share_does_not_fit():
    pf = _pf_with_total(held=59.99)                        # target $60.00: $0.01 of room, price $5
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=60, price=5.0), pf)
    assert s["suggested_shares"] == 0
    assert any("less than the price of one whole share" in note for note in s["notes"])
    assert not any("score too low" in note for note in s["notes"])


def test_advisor_room_under_target_smaller_than_one_share_is_not_called_a_low_score():
    pf = _pf_with_total(held=72.01)                        # score 82 -> target $82.00; $9.99 of room at $10
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=82, price=10.0), pf)
    assert s["suggested_shares"] == 0
    assert any("less than the price of one whole share ($10.00)" in note and "$9.99" in note for note in s["notes"])
    assert not any("score too low" in note for note in s["notes"])


def test_advisor_holding_over_the_hard_cap_names_the_cap():
    pf = _pf_with_total(held=150.0)                        # 15% of $1,000 against a 10% cap
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=90, price=10.0), pf)
    assert s["suggested_shares"] == 0
    assert any("10% max position size" in note and "$100.00" in note for note in s["notes"])
    assert not any("conviction-based target" in note for note in s["notes"])


def test_advisor_zero_score_is_still_a_low_score():
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=0, price=10.0), _pf_with_total(held=10.0))
    assert s["suggested_shares"] == 0
    assert s["notes"][0] == "Opportunity score too low to warrant a position at current risk settings."


def test_advisor_messages_do_not_change_the_sizing():
    s = PortfolioAdvisor(CONFIG).suggest("AAA", opp(score=82, price=10.0), _pf_with_total(held=50.0))
    assert s["suggested_shares"] == 3                      # target $82 - $50 held = $32 -> 3 whole $10 shares
    assert s["notes"] == ["You already hold ~$50 of AAA; this adds to that position."]


def test_review_hold_at_conviction_target_says_why():
    r = run(_pf_with_total(held=60.0), opp(score=60, price=60.0), news())
    assert r.action == "HOLD"
    assert any("conviction-based target" in reason for reason in r.reasons)
    assert r.reasons != ["no reason to add or change"]


def test_review_hold_when_a_whole_share_does_not_fit_says_why():
    r = run(_pf_with_total(held=55.0), opp(score=60, price=10.0), news())     # $5 of room, $10 share
    assert r.action == "HOLD"
    assert any("one whole share" in reason for reason in r.reasons)


def test_reasons_are_not_duplicated():
    r = run(portfolio(qty="60"), opp(), news())
    assert len(r.reasons) == len(set(r.reasons)) and not any("Already at/above" in x for x in r.reasons)
