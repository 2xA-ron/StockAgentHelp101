"""Holdings review: ADD only when every condition supports it; risk checks come first."""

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
    r = run(portfolio(qty="5"), opp(), news())          # 50 of 950 = 5%; cap is 10% = 95 -> room for 45
    assert r.action == "ADD"
    assert r.add_shares == 4 and r.add_dollars == 40.0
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


def test_reasons_are_not_duplicated():
    r = run(portfolio(qty="60"), opp(), news())
    assert len(r.reasons) == len(set(r.reasons)) and not any("Already at/above" in x for x in r.reasons)
