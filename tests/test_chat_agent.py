"""Chat agent: the tool loop, argument validation, and that it cannot place orders."""

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src import chat_agent as ca
from src.db.database import Base
from src.db.models import AlertRule, DecisionRecord, WatchlistItem

CFG = {"base_url": "http://x/v1", "api_key": "k", "model": "m"}


def tool_call(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def script(*steps):
    """A fake model that returns the given assistant messages in order and records what it was sent."""
    seen = []
    it = iter(steps)

    def post(messages, cfg):
        seen.append([dict(m) for m in messages])
        return {"choices": [{"message": next(it)}]}
    post.seen = seen
    return post


@pytest.fixture
def box():
    engine = create_engine("sqlite://", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)

    class FakeAnalyzer:
        config = {}
        def analyze_company(self, s):
            return {"symbol": s, "recommendation": "HOLD", "score": 0.5123, "company_name": "X Corp",
                    "financial_data": {"pe_ratio": 12.345}, "opportunity": {"latest_price": 10.0, "reasons": ["r1"]},
                    "ml": {"verdict": "no_skill", "excess_pct": 3.3}}
    tb = ca.ToolBox(analyzer=FakeAnalyzer(), db_factory=Session, price_fn=lambda s: 10.0,
                    portfolio_fn=lambda: {"source": "manual", "total_equity": 100.0, "cash": 10.0,
                                          "holdings": {"ONDS": {"quantity": 5, "equity": 90.0, "price": 18.0}}})
    tb.Session = Session
    return tb


def test_plain_answer_needs_no_tools(box):
    out = ca.chat([{"role": "user", "content": "hi"}], box, script({"content": "Hello"}), CFG)
    assert out["reply"] == "Hello" and out["tool_calls"] == [] and out["unsupported"] == []


def test_tool_result_is_fed_back_and_reported(box):
    post = script({"content": "", "tool_calls": [tool_call("analyze_stock", {"symbol": "nvda"})]}, {"content": "It's a HOLD."})
    out = ca.chat([{"role": "user", "content": "nvda?"}], box, post, CFG)
    assert out["reply"] == "It's a HOLD."
    assert out["tool_calls"][0]["name"] == "analyze_stock" and out["tool_calls"][0]["result"]["symbol"] == "NVDA"
    tool_msg = post.seen[1][-1]
    assert tool_msg["role"] == "tool" and "HOLD" in tool_msg["content"]


def test_unreliable_ml_number_is_withheld_from_the_model(box):
    r = box.run("analyze_stock", {"symbol": "X"})
    assert r["ml"]["excess_pct_vs_average_stock"] is None and "do not cite" in r["ml"]["note"]


def test_bad_json_arguments_go_back_to_the_model(box):
    post = script({"content": "", "tool_calls": [tool_call("analyze_stock", "{not json")]}, {"content": "sorry"})
    out = ca.chat([{"role": "user", "content": "x"}], box, post, CFG)
    assert "bad tool arguments" in out["tool_calls"][0]["result"]["error"]


@pytest.mark.parametrize("bad", ["", "A B", "x" * 11, "DROP;TABLE"])
def test_symbol_validation(box, bad):
    assert "error" in box.run("analyze_stock", {"symbol": bad})


def test_unknown_tool_including_any_trading_tool(box):
    for name in ("place_order", "buy", "sell", "submit_trade"):
        assert "unknown tool" in box.run(name, {"symbol": "X"})["error"]
    assert not any("order" in t["function"]["name"] or "trade" in t["function"]["name"] for t in ca.TOOLS)


def test_actions_write_and_validate(box):
    assert "done" in box.run("add_to_watchlist", {"symbol": "tygo"})
    assert "done" in box.run("set_alert", {"symbol": "onds", "kind": "price_below", "threshold": 5})
    assert "done" in box.run("log_decision", {"symbol": "onds", "action": "buy", "amount_usd": 10})
    assert "error" in box.run("set_alert", {"symbol": "onds", "kind": "sell_now", "threshold": 5})
    assert "error" in box.run("set_alert", {"symbol": "onds", "kind": "price_below", "threshold": -1})
    assert "error" in box.run("log_decision", {"symbol": "onds", "action": "SHORT"})
    with box.Session() as db:
        assert db.query(WatchlistItem).one().symbol == "TYGO"
        assert db.query(AlertRule).one().threshold == 5
        d = db.query(DecisionRecord).one()
        assert d.action == "BUY" and d.price == 10.0


def test_portfolio_summary_has_weights(box):
    p = box.run("get_portfolio", {})
    assert p["positions"][0]["symbol"] == "ONDS" and p["positions"][0]["weight_pct"] == 90.0
    assert p["largest_position"] == "ONDS" and p["positions"][0]["over_position_cap"] is True
    assert "ONDS exceed the 20% single-position cap" in p["concentration_summary"]


def test_loop_is_capped(box):
    post = script(*[{"content": "", "tool_calls": [tool_call("get_portfolio", {})]}] * (ca.MAX_ROUNDS + 2))
    out = ca.chat([{"role": "user", "content": "x"}], box, post, CFG)
    assert "limit" in out["reply"] and len(out["tool_calls"]) == ca.MAX_ROUNDS


def test_auth_and_transport_errors_are_clear(monkeypatch):
    class R:
        def __init__(self, code): self.status_code, self.text = code, "no"
    monkeypatch.setattr(ca.requests, "post", lambda *a, **k: R(401))
    with pytest.raises(ca.ChatError, match="API key"):
        ca._post([], CFG)
    monkeypatch.setattr(ca.requests, "post", lambda *a, **k: R(402))
    with pytest.raises(ca.ChatError, match="credits are used up"):
        ca._post([], CFG)
    monkeypatch.setattr(ca.requests, "post", lambda *a, **k: R(500))
    with pytest.raises(ca.ChatError, match="500"):
        ca._post([], CFG)


def test_is_configured(monkeypatch):
    for k in ("CHAT_API_KEY", "HF_TOKEN", "CHAT_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    assert not ca.is_configured()
    monkeypatch.setenv("HF_TOKEN", "t")
    assert ca.is_configured()
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("CHAT_BASE_URL", "http://localhost:11434/v1")
    assert ca.is_configured()


def test_system_prompt_forbids_orders_and_invented_numbers():
    assert "never place orders" in ca.SYSTEM_PROMPT and "Never state a price" in ca.SYSTEM_PROMPT


# ----------------------------------------------------------------------------- new tools
PORTFOLIO = {"source": "manual", "total_equity": 100.0, "cash": 10.0,
             "holdings": {"ONDS": {"quantity": 5, "equity": 50.0}, "TYGO": {"quantity": 9, "equity": 40.0}}}


def test_what_if_add_flags_the_cap_and_the_deposit():
    r = ca.what_if_add(PORTFOLIO, "NVDA", 30.0, 20.0)
    assert r["deposit_needed"] == 20.0 and r["total_value_after"] == 120.0          # only $10 cash: $20 must be added first
    assert r["symbol_weight_after_pct"] == 25.0 and r["symbol_over_cap_after"] is True
    assert r["positions_after"][0]["symbol"] == "ONDS" and r["positions_after"][0]["weight_after_pct"] == round(50 / 120 * 100, 1)


def test_what_if_add_within_cash_needs_no_deposit():
    r = ca.what_if_add(PORTFOLIO, "ONDS", 5.0, 20.0)
    assert r["deposit_needed"] == 0.0 and r["total_value_after"] == 100.0 and r["symbol_weight_after_pct"] == 55.0


def test_stress_test_arithmetic():
    r = ca.stress_test(PORTFOLIO, 20)
    assert r["loss_usd"] == 18.0 and r["total_value_after"] == 82.0 and r["portfolio_loss_pct"] == 18.0     # 20% of the $90 invested
    assert r["cash_unaffected"] == 10.0 and r["largest_position"] == "ONDS"
    assert r["largest_position_shock"] == {"scenario": "ONDS alone falls 50%", "loss_usd": 25.0, "portfolio_loss_pct": 25.0}
    assert ca.unsupported_numbers("If ONDS alone falls 50% you lose $25.00, which is 25% of the portfolio.", [r]) == []


def test_new_tools_validate_arguments(box):
    assert "error" in box.run("what_if_add", {"symbol": "X", "amount_usd": -5})
    assert "error" in box.run("stress_test", {"drop_pct": 0})
    assert "error" in box.run("stress_test", {"drop_pct": 95})
    assert "error" in box.run("compare_stocks", {"symbols": ["ONLYONE"]})
    assert "error" in box.run("compare_stocks", {"symbols": "AAPL,MSFT"})


def test_compare_stocks_returns_each(box):
    r = box.run("compare_stocks", {"symbols": ["aaa", "bbb", "aaa"]})
    assert [s["symbol"] for s in r["stocks"]] == ["AAA", "BBB"]                      # de-duplicated, upper-cased


def test_base_rate_reports_limitations(box, monkeypatch):
    ev = {"pattern": {"n": 100, "median_pct": 1.7, "pct_positive": 56.0, "p10_pct": -13.6, "p90_pct": 17.6},
          "any_day": {"median_pct": 1.2}, "horizon_days": 21, "cheap_pct": 15, "verdict": "cheapness_only",
          "limitations": ["Survivorship bias"]}
    monkeypatch.setattr("src.analysis.evidence.load_evidence", lambda: ev)
    r = box.run("historical_base_rate", {})
    assert r["median_return_pct"] == 1.7 and r["worst_1_in_10_pct"] == -13.6 and r["limitations"] == ["Survivorship bias"]
    monkeypatch.setattr("src.analysis.evidence.load_evidence", lambda: None)
    assert "error" in box.run("historical_base_rate", {})


# ----------------------------------------------------------------------------- answer checking
def test_supported_figures_pass_including_rounding_and_percent_scaling():
    results = [{"weight_pct": 47.3, "price": 8.5, "ratio": 0.473, "total": 78.27, "note": "15% below its high"}]
    assert ca.unsupported_numbers("ONDS is 47.3% of your $78.27; about 47%; bought at $8.50; 15% off its high.", results) == []
    assert ca.unsupported_numbers("That is 0.473 of the portfolio", results) == []


def test_invented_figures_are_caught():
    results = [{"weight_pct": 47.3}]
    assert ca.unsupported_numbers("ONDS is 47.3% but TYGO is 91% and worth $1,234.50", results) == ["91%", "$1,234.50"]


def test_small_counts_years_and_the_users_own_numbers_are_ignored():
    assert ca.unsupported_numbers("Two reasons: 3 things in 2026.", [{"x": 1}]) == []
    assert ca.unsupported_numbers("You said $5 is the limit", [{"x": 1}], extra_text="alert me below $5") == []


def test_unsupported_answer_gets_one_rewrite_then_a_visible_warning(box):
    first = {"content": "", "tool_calls": [tool_call("get_portfolio", {})]}
    bad = {"content": "ONDS is 47.3% and TYGO is 91% of your money."}
    post = script(first, bad, bad)                                                    # the model repeats the mistake
    out = ca.chat([{"role": "user", "content": "concentration?"}], box, post, CFG)
    assert out["unsupported"] == ["47.3%", "91%"] or "91%" in out["unsupported"]
    assert "Not verified" in out["reply"] and "91%" in out["reply"]
    assert any("do not appear in any lookup" in m.get("content", "") for m in post.seen[-1])   # the rewrite request was sent


def test_a_corrected_rewrite_is_accepted_cleanly(box):
    first = {"content": "", "tool_calls": [tool_call("get_portfolio", {})]}
    bad = {"content": "TYGO is 91% of your money."}
    good = {"content": "ONDS is 90.0% of your portfolio."}                              # 90.0 is in the tool result
    out = ca.chat([{"role": "user", "content": "x"}], box, script(first, bad, good), CFG)
    assert out["unsupported"] == [] and "Not verified" not in out["reply"] and out["reply"] == good["content"]


def test_answers_without_lookups_are_not_flagged(box):
    out = ca.chat([{"role": "user", "content": "hi"}], box, script({"content": "Happy to help with 100 questions."}), CFG)
    assert out["unsupported"] == []
