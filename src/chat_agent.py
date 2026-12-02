"""
Stock chat agent: a language model that answers by CALLING THIS APP'S OWN TOOLS, never by recalling numbers.

Design rules (they are the whole point):
  * Every figure the model states must come from a tool result in the same conversation.  The tools are ordinary
    deterministic code (the analyzer, news, volume outlook, your portfolio, the position-size advisor).
  * Advisory only.  There is no tool that places an order.  The only "actions" are the safe, reversible ones the
    dashboard already has: add to watchlist, set an alert rule, log a decision.
  * Works with any OpenAI-compatible chat endpoint, chosen in .env, so the model can be swapped without code changes:
        CHAT_BASE_URL   default https://router.huggingface.co/v1   (Ollama: http://localhost:11434/v1)
        CHAT_API_KEY    default $HF_TOKEN                          (Ollama: anything, e.g. "ollama")
        CHAT_MODEL      default meta-llama/Llama-3.1-8B-Instruct   (add ":cheapest" or ":fastest" on HF)
  * Small models are unreliable at tool calling, so tool arguments are validated, errors are handed back to the model to
    retry, the loop is capped, and the UI shows every tool call made so you can check the answer against its sources.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

import requests

DEFAULT_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MAX_ROUNDS = 6
MAX_TOOL_CHARS = 6000          # keep tool output small: small models lose the thread on long contexts

SYSTEM_PROMPT = """You are the research assistant inside a personal, advisory-only stock research app. You help one investor \
with a small portfolio think through stocks. You never place orders and cannot; you can only look things up and, when asked, \
add a symbol to the watchlist, set a price/volume alert, or log a decision.

Rules you must follow:
1. Never state a price, ratio, score, percentage, date or news fact unless it appeared in a tool result in this conversation. \
If you need a number, call a tool. If a tool returns nothing or an error, say the data is unavailable; do not guess.
2. To assess a stock, call analyze_stock. For headlines call get_news. To see what the user owns call get_portfolio. To size \
a purchase call size_position; give its dollar figure and its stated reasons, and never invent a different amount.
3. Be honest about uncertainty. This app measures cheapness, momentum, news coverage and volume; it does not predict the \
future. If ml.verdict is not "skill", say the return model is not reliable and do not cite its number. Volume outlook says \
nothing about direction.
4. Give a clear view when asked ("worth a look / not compelling / too concentrated"), with the two or three reasons that \
drive it and the main risk. Mention concentration when a position is large. Keep answers short and plain; no hype.
5. This is decision support, not financial advice; say so briefly only when giving a view on buying or selling.
6. For "what if I buy $X" use what_if_add, for "how bad could it get" use stress_test, to weigh stocks against each other use \
compare_stocks, and for "how often does this kind of setup work" use historical_base_rate and quote its limitations. \
Do the arithmetic only with numbers a tool returned; if you combine numbers, say you calculated it.
7. Only use set_alert, add_to_watchlist or log_decision when the user clearly asks for that; then say exactly what you did."""


def _tool(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


SYMBOL = {"type": "string", "description": "Ticker symbol, e.g. NVDA"}
TOOLS: List[Dict[str, Any]] = [
    _tool("analyze_stock", "Full read on one stock: verdict, investment score, price setup, valuation, volume outlook, "
          "innovation, return-model view, and reasons.", {"symbol": SYMBOL}, ["symbol"]),
    _tool("get_news", "Recent headlines and the news-coverage trend (buzz, tone) for one stock.", {"symbol": SYMBOL}, ["symbol"]),
    _tool("get_portfolio", "The user's holdings, cash, total value and each position's weight and gain/loss.", {}, []),
    _tool("size_position", "Deterministic, risk-limited suggestion for how much (in dollars) the user could put into one "
          "stock given their portfolio and position cap.", {"symbol": SYMBOL}, ["symbol"]),
    _tool("compare_stocks", "Side-by-side read on 2 to 4 stocks (verdict, scores, setup, valuation, volume outlook).",
          {"symbols": {"type": "array", "items": {"type": "string"}, "description": "2 to 4 tickers"}}, ["symbols"]),
    _tool("what_if_add", "Hypothetical: if the user put this many dollars into a stock, what would each position's weight be, "
          "would it breach the position cap, and how much new deposit would be needed. Changes nothing.",
          {"symbol": SYMBOL, "amount_usd": {"type": "number"}}, ["symbol", "amount_usd"]),
    _tool("stress_test", "Hypothetical: what happens to the portfolio if every holding falls by drop_pct percent, and if "
          "the single largest position alone falls by half. Changes nothing.",
          {"drop_pct": {"type": "number", "description": "Percent fall to test, 1 to 90, e.g. 20"}}, ["drop_pct"]),
    _tool("historical_base_rate", "How 'cheap and starting to turn' setups have historically done over the next month "
          "(median, hit rate, worst 1 in 10), from the app's own study, with its limitations.", {}, []),
    _tool("list_decisions", "The user's logged decisions with the price move since each.", {}, []),
    _tool("add_to_watchlist", "Add a symbol to the user's watchlist so the monitor tracks it. Only when asked.",
          {"symbol": SYMBOL}, ["symbol"]),
    _tool("set_alert", "Create a one-time alert. kind: price_below, price_above, or volume_x (volume at least this many "
          "times normal). Only when asked.",
          {"symbol": SYMBOL, "kind": {"type": "string", "enum": ["price_below", "price_above", "volume_x"]},
           "threshold": {"type": "number", "description": "Price in dollars, or a volume multiple such as 3"}},
          ["symbol", "kind", "threshold"]),
    _tool("log_decision", "Record a decision the user made (not an order). action: BUY, HOLD, SKIP or TRIM. Only when asked.",
          {"symbol": SYMBOL, "action": {"type": "string", "enum": ["BUY", "HOLD", "SKIP", "TRIM"]},
           "amount_usd": {"type": "number"}, "note": {"type": "string"}}, ["symbol", "action"]),
]


def settings() -> Dict[str, Optional[str]]:
    return {"base_url": os.getenv("CHAT_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            "api_key": os.getenv("CHAT_API_KEY") or os.getenv("HF_TOKEN"),
            "model": os.getenv("CHAT_MODEL", DEFAULT_MODEL)}


def timeout_seconds() -> int:
    """Hosted models answer in seconds; an 8B model on CPU can take minutes, so local endpoints get a long default."""
    env = os.getenv("CHAT_TIMEOUT")
    if env:
        return int(env)
    return 900 if any(h in settings()["base_url"] for h in ("localhost", "127.0.0.1")) else 90


DEMO_DISABLED_MESSAGE = ("Chat is turned off in this public demo, so no conversation is ever sent to a hosted "
                         "language model. In the full app the assistant answers only by calling the same "
                         "analysis tools you see on the other tabs.")


def is_configured() -> bool:
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        return False                       # hosted LLM functionality stays off in the demo, whatever is set
    s = settings()
    return bool(s["api_key"]) or "localhost" in s["base_url"] or "127.0.0.1" in s["base_url"]


# --------------------------------------------------------------------------- compact tool outputs
def _r(x: Any, n: int = 2) -> Any:
    return round(x, n) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def summarize_analysis(result: Dict[str, Any]) -> Dict[str, Any]:
    """The analyzer's large result, cut to what the model needs (small models drown in raw JSON)."""
    if result.get("recommendation") in ("UNKNOWN", "ERROR"):
        return {"symbol": result.get("symbol"), "verdict": result.get("recommendation"), "error": result.get("error")}
    fin = result.get("financial_data") or {}
    opp = result.get("opportunity") or {}
    val, tech = opp.get("valuation") or {}, opp.get("technical") or {}
    ml = result.get("ml") or {}
    vo = result.get("volume_outlook") or {}
    inn = result.get("innovation") or {}
    return {
        "symbol": result.get("symbol"), "company": result.get("company_name"), "verdict": result.get("recommendation"),
        "investment_score_0_to_1": _r(result.get("score")), "score_excludes": (result.get("score_basis") or {}).get("missing"),
        "price": opp.get("latest_price"), "setup_score_0_to_100": opp.get("opportunity_score"), "setup_verdict": opp.get("verdict"),
        "off_52w_high_pct": val.get("off_52w_high_pct"), "rsi_14": tech.get("rsi_14"),
        "above_50d_ma": tech.get("above_50d_ma"), "volume_vs_avg": tech.get("volume_ratio"),
        "market_cap": fin.get("market_cap"), "pe_ratio": _r(fin.get("pe_ratio")), "revenue_growth": _r(fin.get("revenue_growth"), 3),
        "one_year_return_pct": _r(fin.get("one_year_return_pct"), 1),
        "reasons": (opp.get("reasons") or [])[:6],
        "volume_outlook": {"level": vo.get("level"), "signals": vo.get("signals")} if vo.get("status") == "ok" else None,
        "innovation": {"score": inn.get("score"), "status": inn.get("status")} if inn else None,
        "ml": {"verdict": ml.get("verdict"), "excess_pct_vs_average_stock": ml.get("excess_pct") if ml.get("verdict") == "skill" else None,
               "note": None if ml.get("verdict") == "skill" else "return model has no reliable skill; do not cite a number"} if ml else None,
    }


def summarize_news(news: Dict[str, Any]) -> Dict[str, Any]:
    if news.get("status") not in ("ok", "empty"):
        return {"error": news.get("error") or "news unavailable"}
    return {"trend": news.get("trend"), "buzz_score_0_to_100": news.get("buzz_score"), "articles_24h": news.get("articles_24h"),
            "usual_per_day": news.get("baseline_per_day"), "recent_tone": news.get("recent_sentiment"),
            "headlines": [{"title": h.get("title"), "source": h.get("source"), "published": h.get("published_at")}
                          for h in (news.get("headlines") or [])[:6]]}


def summarize_portfolio(p: Dict[str, Any], cap_pct: float = 20.0) -> Dict[str, Any]:
    """Holdings with weights, and the concentration verdict stated outright (small models mis-infer it from raw numbers)."""
    total = float(p.get("total_equity") or 0) or 1.0
    rows = []
    for sym, h in (p.get("holdings") or {}).items():
        eq = float(h.get("equity") or 0)
        w = 100 * eq / total
        rows.append({"symbol": sym, "quantity": h.get("quantity"), "equity": _r(eq), "weight_pct": _r(w, 1),
                     "over_position_cap": w > cap_pct,
                     "average_buy_price": h.get("average_buy_price"), "price": h.get("price"),
                     "gain_pct": _r(h.get("percent_change"), 1) if h.get("percent_change") is not None else None})
    rows.sort(key=lambda r: -r["weight_pct"])
    over = [r["symbol"] for r in rows if r["over_position_cap"]]
    return {"source": p.get("source"), "total_value": _r(p.get("total_equity")), "cash": _r(p.get("cash")),
            "position_cap_pct": cap_pct, "largest_position": rows[0]["symbol"] if rows else None,
            "concentration_summary": (f"{', '.join(over)} exceed the {cap_pct:g}% single-position cap "
                                      f"(by weight, not share count)") if over else f"no position exceeds the {cap_pct:g}% cap",
            "positions": rows}


def what_if_add(p: Dict[str, Any], symbol: str, amount: float, cap_pct: float = 20.0) -> Dict[str, Any]:
    """Pure arithmetic on the portfolio: nothing is fetched and nothing is changed."""
    cash = float(p.get("cash") or 0)
    total = float(p.get("total_equity") or 0)
    deposit = max(0.0, amount - cash)                    # money that would have to be added first
    total_after = total + deposit
    holdings = {s: float(h.get("equity") or 0) for s, h in (p.get("holdings") or {}).items()}
    holdings[symbol] = holdings.get(symbol, 0.0) + amount
    rows = sorted(({"symbol": s, "equity_after": _r(v), "weight_after_pct": _r(100 * v / total_after, 1),
                    "over_position_cap": 100 * v / total_after > cap_pct} for s, v in holdings.items()), key=lambda r: -r["weight_after_pct"])
    target = next(r for r in rows if r["symbol"] == symbol)
    return {"symbol": symbol, "amount_usd": _r(amount), "cash_now": _r(cash), "deposit_needed": _r(deposit),
            "total_value_after": _r(total_after), "position_cap_pct": cap_pct,
            "symbol_weight_after_pct": target["weight_after_pct"], "symbol_over_cap_after": target["over_position_cap"],
            "positions_after": rows, "note": "hypothetical; nothing was bought or changed"}


def stress_test(p: Dict[str, Any], drop_pct: float) -> Dict[str, Any]:
    total = float(p.get("total_equity") or 0)
    cash = float(p.get("cash") or 0)
    holdings = {s: float(h.get("equity") or 0) for s, h in (p.get("holdings") or {}).items()}
    invested = sum(holdings.values())
    loss = invested * drop_pct / 100
    out = {"scenario": f"every holding falls {drop_pct:g}%", "total_value_now": _r(total),
           "loss_usd": _r(loss), "total_value_after": _r(total - loss),
           "portfolio_loss_pct": _r(100 * loss / total, 1) if total else None, "cash_unaffected": _r(cash)}
    if holdings and total:
        big, eq = max(holdings.items(), key=lambda kv: kv[1])
        out["largest_position"] = big
        out["largest_position_shock"] = {"scenario": f"{big} alone falls 50%", "loss_usd": _r(eq / 2),
                                         "portfolio_loss_pct": _r(100 * (eq / 2) / total, 1)}
    out["note"] = "hypothetical arithmetic on current values, not a prediction"
    return out


# --------------------------------------------------------------------------- answer checking
_NUM = re.compile(r"(?<![\w.])[-+]?\$?\d(?:[\d,]*\d)?(?:\.\d+)?%?")      # a trailing full stop or comma is punctuation, not part of the figure


def _numbers_in(text: str) -> List[float]:
    out = []
    for m in _NUM.finditer(text):
        raw = m.group(0).replace("$", "").replace(",", "").replace("%", "").lstrip("+")
        try:
            out.append(float(raw))
        except ValueError:
            pass
    return out


def _leaf_numbers(obj: Any, acc: List[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(_numbers_in(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _leaf_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _leaf_numbers(v, acc)


def unsupported_numbers(reply: str, tool_results: List[Any], extra_text: str = "") -> List[str]:
    """Figures in `reply` that appear in no tool result (allowing rounding, and percent vs fraction).  Small whole numbers,
    years and figures the user typed themselves are ignored: they are counts, dates and the user's own words."""
    known: List[float] = []
    for r in tool_results:
        _leaf_numbers(r, known)
    known += _numbers_in(extra_text)
    bad: List[str] = []
    for m in _NUM.finditer(reply):
        token = m.group(0)
        raw = token.replace("$", "").replace(",", "").replace("%", "").lstrip("+")
        try:
            v = float(raw)
        except ValueError:
            continue
        v = abs(v)
        is_plain_int = "." not in raw and "$" not in token and "%" not in token
        if (is_plain_int and v <= 10) or (is_plain_int and 1900 <= v <= 2100):
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** -decimals + 1e-9
        if not any(abs(v - abs(k)) <= tol or abs(v - abs(k) * 100) <= tol or abs(v * 100 - abs(k)) <= tol * 100 for k in known):
            bad.append(token)
    return list(dict.fromkeys(bad))


# --------------------------------------------------------------------------- tools
class ToolBox:
    """Executes tool calls against the app.  Dependencies are injectable so tests need no network."""

    def __init__(self, analyzer: Any = None, db_factory: Optional[Callable[[], Any]] = None,
                 portfolio_fn: Optional[Callable[[], Dict[str, Any]]] = None, price_fn: Optional[Callable[[str], Optional[float]]] = None):
        self._analyzer = analyzer
        self._db_factory = db_factory
        self._portfolio_fn = portfolio_fn
        self._price_fn = price_fn

    @property
    def analyzer(self):
        if self._analyzer is None:
            from src.stock_analyzer import StockAnalyzer
            self._analyzer = StockAnalyzer()
        return self._analyzer

    def _db(self):
        if self._db_factory is None:
            from src.db.database import SessionLocal
            self._db_factory = SessionLocal
        return self._db_factory()

    def _portfolio(self) -> Dict[str, Any]:
        if self._portfolio_fn:
            return self._portfolio_fn()
        from src import portfolio_source
        return portfolio_source.get_portfolio()

    @staticmethod
    def _symbol(args: Dict[str, Any]) -> str:
        s = str(args.get("symbol") or "").strip().upper()
        if not s or len(s) > 10 or not all(c.isalnum() or c in ".-" for c in s):
            raise ValueError("symbol must be a ticker such as NVDA")
        return s

    def run(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return fn(args)
        except Exception as exc:                                    # handed back to the model so it can correct itself
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _t_analyze_stock(self, a):
        return summarize_analysis(self.analyzer.analyze_company(self._symbol(a)))

    def _t_get_news(self, a):
        sym = self._symbol(a)
        return summarize_news(self.analyzer.news_and_trend(sym, self.analyzer.company_name(sym)))

    def _t_get_portfolio(self, a):
        return summarize_portfolio(self._portfolio(), self._cap_pct())

    def _t_size_position(self, a):
        from src.analysis.portfolio_advisor import PortfolioAdvisor
        sym = self._symbol(a)
        opp = self.analyzer.opportunity.analyze(sym, self.analyzer.financial_analyzer.get_data(sym))
        s = PortfolioAdvisor(self.analyzer.config).suggest(sym, opp, self._portfolio())
        return {k: v for k, v in s.items() if k not in ("raw",)}

    def _t_compare_stocks(self, a):
        raw = a.get("symbols")
        if not isinstance(raw, list) or not 2 <= len(raw) <= 4:
            raise ValueError("symbols must be a list of 2 to 4 tickers")
        syms = list(dict.fromkeys(self._symbol({"symbol": x}) for x in raw))
        with ThreadPoolExecutor(max_workers=len(syms)) as pool:
            results = list(pool.map(lambda x: summarize_analysis(self.analyzer.analyze_company(x)), syms))
        return {"stocks": results}

    def _t_what_if_add(self, a):
        sym = self._symbol(a)
        amount = float(a.get("amount_usd"))
        if amount <= 0:
            raise ValueError("amount_usd must be positive")
        return what_if_add(self._portfolio(), sym, amount, self._cap_pct())

    def _t_stress_test(self, a):
        drop = float(a.get("drop_pct"))
        if not 0 < drop <= 90:
            raise ValueError("drop_pct must be between 1 and 90")
        return stress_test(self._portfolio(), drop)

    def _t_historical_base_rate(self, a):
        from src.analysis import evidence
        ev = evidence.load_evidence()
        if not ev:
            return {"error": "the historical study has not been run yet"}
        p, base = ev.get("pattern") or {}, ev.get("any_day") or {}
        return {"setup": f"stocks at least {ev.get('cheap_pct')}% below their 52-week high that are starting to turn",
                "horizon_days": ev.get("horizon_days"), "events": p.get("n"), "median_return_pct": p.get("median_pct"),
                "pct_positive": p.get("pct_positive"), "worst_1_in_10_pct": p.get("p10_pct"), "best_1_in_10_pct": p.get("p90_pct"),
                "average_stock_median_pct": base.get("median_pct"), "verdict": ev.get("verdict"),
                "limitations": ev.get("limitations")}

    def _cap_pct(self) -> float:
        return float((self.analyzer.config.get("risk_management") or {}).get("max_position_size_percent", 20))

    def _t_list_decisions(self, a):
        from src.db.models import DecisionRecord
        from src.decision_log import summarize, with_outcome
        db = self._db()
        try:
            rows = db.query(DecisionRecord).order_by(DecisionRecord.created_at.desc()).limit(20).all()
            out = [with_outcome({"symbol": r.symbol, "action": r.action, "amount_usd": r.amount_usd, "note": r.note,
                                 "price": r.price, "created_at": r.created_at.isoformat() if r.created_at else None}) for r in rows]
        finally:
            db.close()
        return {"decisions": out, "track_record": summarize(out)}

    def _t_add_to_watchlist(self, a):
        from src.db.models import WatchlistItem
        sym = self._symbol(a)
        db = self._db()
        try:
            if not db.query(WatchlistItem).filter(WatchlistItem.symbol == sym).first():
                db.add(WatchlistItem(symbol=sym))
                db.commit()
        finally:
            db.close()
        return {"done": f"{sym} is on the watchlist"}

    def _t_set_alert(self, a):
        from src.db.models import AlertRule
        sym = self._symbol(a)
        kind = a.get("kind")
        if kind not in ("price_below", "price_above", "volume_x"):
            raise ValueError("kind must be price_below, price_above or volume_x")
        threshold = float(a.get("threshold"))
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        db = self._db()
        try:
            db.add(AlertRule(symbol=sym, kind=kind, threshold=threshold, active=1))
            db.commit()
        finally:
            db.close()
        return {"done": f"alert set: {sym} {kind} {threshold:g} (fires once)"}

    def _t_log_decision(self, a):
        from src.db.models import DecisionRecord
        from src.decision_log import ACTIONS, current_price
        sym = self._symbol(a)
        action = str(a.get("action") or "").upper()
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        price = self._price_fn(sym) if self._price_fn else current_price(sym)
        db = self._db()
        try:
            db.add(DecisionRecord(symbol=sym, action=action, amount_usd=a.get("amount_usd"), note=a.get("note"), price=price))
            db.commit()
        finally:
            db.close()
        return {"done": f"logged {action} {sym}" + (f" at about ${price:.2f}" if price else "")}


# --------------------------------------------------------------------------- the loop
class ChatError(Exception):
    pass


def _post(messages: List[Dict[str, Any]], cfg: Dict[str, Optional[str]], timeout: Optional[int] = None) -> Dict[str, Any]:
    from src.demo_data import is_demo_mode
    if is_demo_mode():
        raise ChatError(DEMO_DISABLED_MESSAGE)
    timeout = timeout or timeout_seconds()
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    try:
        resp = requests.post(f"{cfg['base_url']}/chat/completions", headers=headers, timeout=timeout,
                             json={"model": cfg["model"], "messages": messages, "tools": TOOLS, "tool_choice": "auto",
                                   "temperature": 0.2, "max_tokens": 900})
    except requests.RequestException as exc:
        raise ChatError(f"could not reach the chat model at {cfg['base_url']}: {exc}") from exc
    if resp.status_code == 402:
        raise ChatError("the hosted model provider says this account's credits are used up. Add credits (for Hugging Face: "
                        "huggingface.co/settings/billing), or switch to a local model by setting CHAT_BASE_URL="
                        "http://localhost:11434/v1 and CHAT_MODEL in .env")
    if resp.status_code in (401, 403):
        raise ChatError("the chat model rejected the API key (check CHAT_API_KEY / HF_TOKEN in .env)")
    if resp.status_code >= 400:
        raise ChatError(f"chat model error {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _clip(obj: Any) -> str:
    text = json.dumps(obj, default=str)
    return text if len(text) <= MAX_TOOL_CHARS else text[:MAX_TOOL_CHARS] + '..."(truncated)'


def chat(history: List[Dict[str, Any]], toolbox: Optional[ToolBox] = None, post: Optional[Callable] = None,
         cfg: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    """
    history: prior turns as [{"role": "user"|"assistant", "content": str}, ...] ending with the new user message.
    Returns {"reply": str, "tool_calls": [{"name", "args", "result"}]}.  Raises ChatError on transport/auth problems.
    """
    cfg = cfg or settings()
    post = post or _post
    toolbox = toolbox or ToolBox()
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m["role"], "content": m["content"]} for m in history if m.get("role") in ("user", "assistant")]
    used: List[Dict[str, Any]] = []
    revised = False
    tool_rounds = 0
    for _ in range(MAX_ROUNDS + 2):                    # tool rounds are capped below; the extra turn is the one allowed rewrite
        data = post(messages, cfg)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatError(f"unexpected response from the chat model: {str(data)[:300]}") from exc
        calls = msg.get("tool_calls") or []
        if not calls:
            reply = (msg.get("content") or "").strip() or "(no answer)"
            if not used:
                return {"reply": reply, "tool_calls": used, "unsupported": []}
            user_text = " ".join(m["content"] for m in history if m.get("role") == "user")
            bad = unsupported_numbers(reply, [u["result"] for u in used], user_text)
            if bad and not revised:                # one chance to fix it: rewrite using only figures a lookup returned
                revised = True
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    "Check: these figures do not appear in any lookup result: " + ", ".join(bad) + ". Rewrite your answer using "
                    "only figures the lookups returned (or say the figure isn't available). If you calculated a figure, say so.")})
                continue
            if bad:
                reply += ("\n\n⚠ Not verified: " + ", ".join(bad) + " did not appear in the app's lookups (they may be the "
                          "model's own arithmetic or a guess). Check before relying on them.")
            return {"reply": reply, "tool_calls": used, "unsupported": bad}
        if tool_rounds >= MAX_ROUNDS:
            break
        tool_rounds += 1
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
                result = toolbox.run(name, args)
            except (ValueError, TypeError) as exc:
                args, result = {}, {"error": f"bad tool arguments: {exc}"}
            used.append({"name": name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": _clip(result)})
    return {"reply": "I couldn't finish that within my tool-use limit; try a narrower question.", "tool_calls": used}
