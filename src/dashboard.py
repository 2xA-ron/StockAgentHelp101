"""
Streamlit dashboard for StockHelpAgent101.

Run with:
    streamlit run src/dashboard.py

Connects to the FastAPI backend (API_URL, default http://localhost:8000) using API_KEY.
Advisory only: nothing here places orders.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import ui_theme as ui
from src.demo_data import INSTRUMENTS, atomic_write_text, is_demo_mode, is_public_mode, read_cache_text

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

RELOGIN_CMD = "python -m src.robinhood_reader --login"

# Demo mode (synthetic data).  True if this process or its API says so; main() refuses to render demo
# labels over a live API.  `say(live, demo)` picks the wording that is true for the running mode.
DEMO = is_demo_mode()
DEMO_DEFAULT_SYMBOL = "CRVN"
# Read-only public demo (DEMO_PUBLIC): controls that would change the shared demo state are shown but disabled.
# The API refuses those requests regardless (backend/main.py); this only explains it to the visitor.
PUBLIC = is_public_mode()
READ_ONLY_HELP = ("Turned off in the public demo, so every visitor sees the same sample data. "
                  "Run the demo locally (./start_demo.sh) to try it.")


def say(live: str, demo: str) -> str:
    return demo if DEMO else live


def unless_public(help_text: str) -> str:
    """A control's tooltip: why it is disabled in the public demo, else its usual help."""
    return READ_ONLY_HELP if PUBLIC else help_text


# ----------------------------------------------------------------------------- API
def api_get(path, **params):
    resp = requests.get(f"{API_URL}{path}", headers=HEADERS, params=params, timeout=180)
    resp.raise_for_status()
    return resp.json()


def api_post(path, json=None, timeout=180):
    resp = requests.post(f"{API_URL}{path}", headers=HEADERS, json=json, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_put(path, json=None):
    resp = requests.put(f"{API_URL}{path}", headers=HEADERS, json=json, timeout=60)
    resp.raise_for_status()
    return resp.json()


def api_delete(path):
    resp = requests.delete(f"{API_URL}{path}", headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_online() -> bool:
    return backend_mode() is not None


def backend_health():
    """The API's /health answer ({"mode": "demo"|"live", "public": bool}), or None if it can't be reached
    (checked once per run)."""
    if "_backend_health" not in st.session_state.get("_run_cache", {}):
        try:
            resp = requests.get(f"{API_URL}/health", timeout=3)
            health = resp.json() if resp.ok else None
        except (requests.RequestException, ValueError):
            health = None
        st.session_state.setdefault("_run_cache", {})["_backend_health"] = health if isinstance(health, dict) else None
    return st.session_state["_run_cache"]["_backend_health"]


def backend_mode():
    """'demo' or 'live' as reported by the API's /health, or None if it can't be reached."""
    health = backend_health()
    return (health.get("mode") or "live") if health is not None else None


def html(markup: str):
    st.markdown(ui.html_dollars(markup), unsafe_allow_html=True)


def note(kind: str, text: str):
    """st.warning / st.info / st.caption / st.success with $ made safe from LaTeX rendering."""
    getattr(st, kind)(ui.md_dollars(text))


def store(key, default=None):
    return st.session_state.get(key, default)


def explain_error(e: Exception) -> str:
    if isinstance(e, requests.ConnectionError):
        return say("Cannot reach the backend. Start everything with ./start.sh",
                   "Cannot reach the demo backend. Start it with ./start_demo.sh")
    if isinstance(e, requests.HTTPError) and e.response is not None:
        try:
            return str(e.response.json().get("detail", e))
        except ValueError:
            return str(e)
    return str(e)


# ----------------------------------------------------------------------------- charts
T = ui.get_theme(None)          # the active theme; set at the start of every run in main()


def chart_layout(margin=None):
    c = T.chart
    return dict(template=c["template"], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Mono, Share Tech Mono, monospace", color=c["text"], size=12),
                margin=margin or dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"))


def trajectory_chart(chart, key="traj"):
    """Price with MA50/MA200 and an RSI panel.  No fixed height: CSS sizes it from the window (see ui_theme)."""
    if chart.get("status") != "ok":
        st.info("No chart data available for this symbol.")
        return
    c = T.chart
    d = chart["dates"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(
        x=d, open=chart["open"], high=chart["high"], low=chart["low"], close=chart["close"], name="Price",
        increasing_line_color=c["up"], increasing_fillcolor=c["up"],
        decreasing_line_color=c["down"], decreasing_fillcolor=c["down"]), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=chart["ma50"], name="MA50", line=dict(width=1.5, color=c["ma50"])), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=chart["ma200"], name="MA200", line=dict(width=1.5, color=c["ma200"])), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=chart["rsi_14"], name="RSI 14", line=dict(width=1.4, color=c["rsi"])), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color=c["down"], opacity=.55, row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=c["up"], opacity=.55, row=2, col=1)
    fig.update_layout(autosize=True, xaxis_rangeslider_visible=False, **chart_layout())
    fig.update_xaxes(gridcolor=c["grid"])
    fig.update_yaxes(gridcolor=c["grid"])
    with st.container(key=f"traj-{key}"):
        st.plotly_chart(fig, width="stretch", height="stretch", theme=None, config={"responsive": True, "displaylogo": False})


def buzz_gauge(value, height=170):
    c, tk = T.chart, T.tokens
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value or 0, number=dict(font=dict(family=tk["font-h"].split(",")[0].strip("'"), size=30, color=c["text"])),
        gauge=dict(axis=dict(range=[0, 100], tickcolor=tk["muted"]), bar=dict(color=tk["accent"]), bgcolor=c["gauge_bg"], borderwidth=0,
                   steps=[dict(range=[0, 35], color=c["gauge_low"]), dict(range=[35, 65], color=c["gauge_mid"]),
                          dict(range=[65, 100], color=c["gauge_high"])])))
    fig.update_layout(height=height, **chart_layout(dict(t=10, b=0, l=34, r=34)))
    st.plotly_chart(fig, width="stretch", theme=None)


def chart_for(symbol, key="chart"):
    try:
        trajectory_chart(api_get(f"/chart/{symbol}"), key)
    except Exception as e:
        st.caption(f"Chart unavailable: {explain_error(e)}")


# ----------------------------------------------------------------------------- shared pieces
def portfolio_fit(symbol):
    """Advisor's read on what this stock means for *your* portfolio (position limits, cash reserve)."""
    try:
        data = api_get(f"/portfolio/suggest/{symbol}")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 401:
            html('<div class="empty"><b>No portfolio connected</b>Add your holdings in the sidebar to see '
                 'position sizing for this stock.</div>')
        else:
            st.caption(f"Portfolio fit unavailable: {explain_error(e)}")
        return
    except Exception as e:
        st.caption(f"Portfolio fit unavailable: {explain_error(e)}")
        return
    s = data.get("suggestion", {})
    shares = s.get("suggested_shares", 0)
    html(ui.badge("ADD ROOM" if shares else "NO ROOM", "good" if shares else "muted")
         + f' <span class="feed-meta">source: {ui.esc(data.get("portfolio_source"))}</span>')
    html(ui.rows([
        ("Suggested", f"{shares} share(s) · {ui.money(s.get('suggested_dollars'))}"),
        ("Share of portfolio", ui.pct(s.get("pct_of_portfolio"))),
        ("Buying power after", ui.money(s.get("buying_power_after"))),
        ("Stop-loss reference", ui.money(s.get("stop_loss_price"))),
    ]))
    for n in s.get("notes") or []:
        note("caption", f"• {n}")


def sidebar():
    with st.sidebar:
        html(ui.brand(T, sidebar=True))
        if DEMO:
            html('<div class="demo-tag">' + ui.pill("Demo · synthetic data", "warn") + "</div>")
        keys = list(ui.THEMES)
        st.segmented_control("Theme", keys, default=T.key, key="theme", label_visibility="collapsed",
                             format_func=lambda k: ui.THEMES[k].label.split()[0],
                             help="和 Washi and ☀ Daylight are light and easiest on the eyes in daylight; 🕹 Arcade is a retro game look; 🌙 Sumi is a soft dark for evenings.")
        st.caption(f"Theme: {T.label}")
        online = api_online()
        try:
            status = api_get("/portfolio/status") if online else {}
        except Exception:
            status = {}
        source = status.get("active_source")
        html(ui.pill(say("API online", "Demo API online") if online else "API offline", "good" if online else "bad")
             + ui.pill({"robinhood": "Robinhood · live", "manual": say("Manual portfolio", "Fictional portfolio")}.get(source, "No portfolio"),
                       {"robinhood": "good", "manual": "warn"}.get(source, "bad")))

        st.markdown("### Portfolio")
        if source:
            try:
                p = api_get("/portfolio")
                html(ui.rows([
                    ("Total value", ui.money(p.get("total_equity"))),
                    ("Cash", ui.money(p.get("cash"))),
                    ("Positions", len([1 for h in (p.get("holdings") or {}).values() if float(h.get("quantity") or 0) > 0])),
                ]))
            except Exception:
                st.caption("Portfolio unavailable right now.")
        else:
            st.caption("Robinhood session expired. Re-login in a terminal:")
            st.code(RELOGIN_CMD, language="bash")
            st.caption("…or enter holdings by hand below.")

        with st.expander("Edit holdings manually"):
            if PUBLIC:
                st.caption("Editing the sample portfolio is turned off in the public demo. "
                           "Run the demo locally (./start_demo.sh) to enter your own holdings.")
            cash = st.number_input("Cash ($)", min_value=0.0, value=0.0, step=1.0, key="manual_cash", disabled=PUBLIC,
                                   help=unless_public("Enter your buying power if it differs from cash (e.g. unsettled funds)."))
            up = st.file_uploader("Import CSV", type="csv", disabled=PUBLIC,
                                  help=unless_public("Columns: symbol, quantity; optional: price, average_buy_price"))
            df = pd.read_csv(up) if (up is not None and not PUBLIC) else pd.DataFrame(
                {"symbol": [""], "quantity": [0.0], "price": [None], "average_buy_price": [None]})
            edited = st.data_editor(df, num_rows="dynamic", key="manual_holdings", hide_index=True, disabled=PUBLIC)
            if st.button("Save holdings", key="save_manual", width="stretch", disabled=PUBLIC,
                         help=unless_public("Replace the portfolio with these holdings")):
                def num(v):
                    return None if pd.isna(v) else float(v)
                holdings = [{"symbol": str(r["symbol"]), "quantity": float(r["quantity"] or 0), "price": num(r.get("price")),
                             "average_buy_price": num(r.get("average_buy_price"))}
                            for _, r in edited.iterrows() if str(r["symbol"]).strip()]
                try:
                    api_put("/portfolio/manual", {"cash": cash, "holdings": holdings})
                    st.success("Saved.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Save failed: {explain_error(e)}")

        with st.expander("My watchlist & alerts"):
            try:
                wl = api_get("/watchlist")
            except Exception:
                wl = []
            if wl:
                for w in wl:
                    wc = st.columns([3, 1])
                    wc[0].markdown(f'<span class="symbol">{ui.esc(w["symbol"])}</span>', unsafe_allow_html=True)
                    if wc[1].button("✕", key=f"wl_rm_{w['symbol']}", help=unless_public("Remove"), disabled=PUBLIC):
                        try:
                            api_delete(f"/watchlist/{w['symbol']}")
                        except Exception as e:
                            st.error(explain_error(e))
                        st.rerun()
            elif PUBLIC:
                st.caption("Empty in the public demo: adding to the watchlist is turned off.")
            else:
                st.caption("Nothing added yet. Use \"+ Watchlist\" on the Scout or Analyze tab.")
            st.markdown("**Your custom alert rules**")
            try:
                rules = api_get("/alert-rules")
            except Exception:
                rules = []
            active_rules = [r for r in rules if r["active"]]
            if active_rules:
                for rr in active_rules:
                    rc = st.columns([3, 1])
                    label = {"price_below": "below", "price_above": "above", "volume_x": "volume ≥"}[rr["kind"]]
                    unit = "x" if rr["kind"] == "volume_x" else ""
                    rc[0].caption(f"{rr['symbol']}: {label} {rr['threshold']:g}{unit}")
                    if rc[1].button("✕", key=f"rule_rm_{rr['id']}", help=unless_public("Cancel"), disabled=PUBLIC):
                        try:
                            api_delete(f"/alert-rules/{rr['id']}")
                        except Exception as e:
                            st.error(explain_error(e))
                        st.rerun()
            elif PUBLIC:
                st.caption("None: adding alert rules is turned off in the public demo.")
            else:
                st.caption("None set. Add one from the Analyze tab.")
        st.divider()
        if PUBLIC:
            st.caption("Public demo: every figure is synthetic, and it is read-only. Explore, analyze and plan freely; "
                       "saving, scanning and logging are turned off so every visitor sees the same sample data.")
        elif DEMO:
            st.caption("Public demo: every figure is synthetic. Edits you make here change only this demo's "
                       "sample data, and it resets when the demo restarts.")
        st.caption("Analysis and decision support only. It never places orders, and nothing here is financial advice.")


# ----------------------------------------------------------------------------- Overview
def relative_time(iso: str) -> str:
    try:
        t = datetime.fromisoformat(iso)
        t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        mins = int((datetime.now(timezone.utc) - t).total_seconds() // 60)
    except (TypeError, ValueError):
        return ""
    return f"{mins}m ago" if mins < 90 else (f"{mins // 60}h ago" if mins < 2880 else f"{mins // 1440}d ago")


def holding_card(r):
    weight, gl = r.get("weight_pct"), r.get("gain_loss_pct")
    with st.container(border=True):
        top = st.columns([2, 5, 3])
        top[0].markdown(f'<span class="symbol">{ui.esc(r["symbol"])}</span>', unsafe_allow_html=True)
        top[1].markdown(ui.badge(r["action"]) + (
            f' <span class="feed-meta">{ui.esc(ui.pct(gl, signed=True))} vs your cost</span>' if gl is not None else ""),
            unsafe_allow_html=True)
        top[2].markdown(ui.bar(weight, "accent" if (weight or 0) > 5 else "info",
                               f"{weight:.0f}% of portfolio" if weight is not None else "weight n/a"), unsafe_allow_html=True)
        if r["action"] == "ADD":
            note("success", f"Within your limits: up to {r['add_shares']} whole share(s) ({ui.money(r['add_dollars'])}).")
        html(ui.reasons(r.get("reasons") or []))


def idea_card(idea):
    """A buy idea as a short briefing: amount, funding, why, risk in dollars, and the historical evidence with its limits."""
    html(f"<b>{ui.esc(idea['headline'])}</b>")
    if not idea.get("amount"):
        return
    f, r = idea.get("funding") or {}, idea.get("risk") or {}
    c = st.columns(3)
    c[0].markdown(ui.kpi("Suggested amount", ui.money(idea["amount"]), f"about {idea['approx_shares']:.3f} shares at {ui.money(idea['price'])}", "good"), unsafe_allow_html=True)
    dep = f.get("deposit_needed") or 0
    c[1].markdown(ui.kpi("To act on it, add", ui.money(dep, 0) if dep else "nothing", f"cash now {ui.money(f.get('cash_now'))}; keeps your {f.get('reserve_pct', 10):.0f}% reserve" if dep else "your cash already covers it", "warn" if dep else "good"), unsafe_allow_html=True)
    c[2].markdown(ui.kpi("Then it would be", f"{idea['weight_after_pct']:.0f}%", "of your portfolio", "info"), unsafe_allow_html=True)
    st.write("")
    if DEMO and not idea.get("evidence"):
        # The app's caution for "no evidence" says history shows no edge; in the demo no history was studied.
        note("warning", "No historical study runs in the demo, so treat this as something to research, not a signal.")
    elif idea.get("caution"):
        note("warning", idea["caution"])
    st.markdown("**Why**")
    html(ui.reasons(idea.get("why") or []))
    if idea.get("watch_outs"):
        st.markdown("**Watch-outs**")
        html(ui.reasons(idea["watch_outs"]))
    st.write("")
    st.markdown("**Risk, in dollars**")
    rows = [("If it falls to the stop-loss", f"{ui.money(r.get('stop_loss_price'))}  →  lose about {ui.money(r.get('max_loss_if_stopped'))}")]
    if r.get("pattern_worst_10pct_loss") is not None:
        rows.append(("Worst 1 month in 10 (historical)", f"lose about {ui.money(r['pattern_worst_10pct_loss'])} or more"))
    s21 = r.get("stock_21d")
    if s21:
        rows.append(("This stock's past-year monthly range", f"{s21['p10_pct']:+.0f}% to {s21['p90_pct']:+.0f}% (10th to 90th percentile)"))
    html(ui.rows(rows))
    ev = idea.get("evidence")
    st.write("")
    st.markdown("**Historical evidence**")
    if ev:
        badge_kind = {"edge": "good", "cheapness_only": "warn", "no_edge": "bad"}.get(ev["verdict"], "muted")
        html(ui.badge({"edge": "edge over cheapness", "cheapness_only": "edge is from cheapness", "no_edge": "no reliable edge"}.get(ev["verdict"], "too few cases"), badge_kind))
        for line in ev["lines"]:
            note("caption", line)
        with st.expander("What this evidence can't tell you"):
            for line in idea.get("caveats") or []:
                note("caption", "• " + line)
    else:
        note("caption", say("No historical study available yet (the monitor builds one automatically).",
                            "Not computed in the demo: a historical study over synthetic prices would mean nothing."))


def shortlist_panel():
    """The wide scan's underdog shortlist: what the monitor is watching beyond your holdings and watchlist."""
    try:
        sl = api_get("/monitor/shortlist")
    except Exception:
        return
    cands = sl.get("candidates") or []
    title = f"Underdog shortlist ({len(cands)})" if cands else "Underdog shortlist (not built yet)"
    with st.expander(title):
        if sl.get("generated_at"):
            note("caption", f"Cheapest, best-setting-up of {sl.get('with_history', '?')} "
                            + say("small/mid-caps", "fictional small/mid-caps")
                            + f", ranked by price alone ({sl['age_hours']:.0f}h ago). "
                            + say("The monitor checks news and fundamentals for these every scan.",
                                  "The startup scan checked news and fundamentals for these." if PUBLIC
                                  else "The Scan button checks news and fundamentals for these."))
            html(ui.table(
                [("symbol", "Symbol", "text"), ("score", "Setup", "bar"), ("off", "Off high", "pct"), ("rsi", "RSI", "num"),
                 ("turning", "Turning", "text"), ("price", "Price", "money")],
                [{"symbol": c["symbol"], "score": c["score"], "off": c["off_high_pct"], "rsi": c.get("rsi"),
                  "turning": ", ".join(c.get("turning") or []) or "—", "price": c.get("price")} for c in cands]))
        else:
            st.caption(say("The monitor builds this automatically on its first run (a few minutes).",
                           "Not built yet. Press Rebuild now (a few seconds on the demo's 30 fictional stocks)."))
        if st.button("Rebuild now", key="wide_scan_btn", disabled=PUBLIC,
                     help=unless_public(say("Re-rank the whole S&P 400/600 by price (a few minutes)",
                                            "Re-rank the demo's 30 fictional small/mid-caps by price"))):
            with st.spinner(say("Downloading prices for about a thousand stocks…", "Ranking the demo universe…")):
                try:
                    api_post("/monitor/wide-scan", timeout=600)
                except Exception as e:
                    st.error(explain_error(e))
            st.rerun()


def run_review():
    try:
        st.session_state["review"] = api_get("/portfolio/review")
        st.session_state.pop("review_error", None)
    except Exception as e:
        st.session_state["review_error"] = explain_error(e)


def overview_tab():
    if DEMO and not st.session_state.get("_auto_review_done"):
        # A visitor should land on a populated overview, not on empty tiles: review once per session, automatically.
        st.session_state["_auto_review_done"] = True
        with st.spinner("Reviewing the demo portfolio…"):
            run_review()
    review = store("review")
    alerts = None
    try:
        alerts = [a for a in api_get("/alerts") if (a.get("meta") or {}).get("signal")]
    except Exception:
        pass

    with st.container(key="kpis-overview"):
        k = st.columns(4)
    alert_kpi = ui.kpi("Alerts", len(alerts) if alerts is not None else "—",
                       say("since the monitor started", "from demo scans (no background monitor)"),
                       "accent" if alerts else "muted")
    if review:
        holds = review["reviews"]
        counts = {a: sum(1 for r in holds if r["action"] == a) for a in ("ADD", "HOLD", "REVIEW", "UNKNOWN")}
        cells = [
            ui.kpi("Total value", ui.money(review["total_equity"]), f"source: {review['source']}"),
            ui.kpi("Cash", ui.money(review["cash"])),
            ui.kpi("Positions", len(holds), " · ".join(f"{n} {a.lower()}" for a, n in counts.items() if n) or None),
            alert_kpi,
        ]
    else:
        cells = [ui.kpi("Total value", "—", "run a review", "muted"), ui.kpi("Cash", "—", None, "muted"),
                 ui.kpi("Positions", "—", None, "muted"), alert_kpi]
    for col, cell in zip(k, cells):
        col.markdown(cell, unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(key="hdr-holdings"):
            head = st.columns([3, 1])
        head[0].markdown("### Holdings review")
        st.caption("Review adds whole shares to a conviction-based target; Plan allocations may use fractional dollars.")
        if head[1].button("Review", key="review_btn", width="stretch", help="Checks each holding against news, price setup and your limits"):
            with st.spinner("Checking each holding…"):
                run_review()
            st.rerun()
        if store("review_error"):
            html('<div class="empty"><b>No portfolio to review</b>' + ui.esc(store("review_error")) + "</div>")
        elif not review:
            html('<div class="empty"><b>Nothing reviewed yet</b>Press Review to get an ADD / HOLD / REVIEW read on every '
                 "stock you own, based on your position size, cost, price setup and recent news.</div>")
        else:
            order = {"ADD": 0, "REVIEW": 1, "UNKNOWN": 2, "HOLD": 3}
            for r in sorted(review["reviews"], key=lambda x: order.get(x["action"], 9)):
                holding_card(r)
    with right:
        with st.container(key="hdr-signals"):
            head = st.columns([3, 1])
        head[0].markdown("### Signal feed")
        if head[1].button("Scan", key="scan_btn", width="stretch", disabled=PUBLIC,
                          help=unless_public(say("Run the news + price monitor now",
                                                 "Run the news + price check once, on the synthetic data"))):
            with st.spinner("Scanning headlines and prices…"):
                try:
                    result = api_post("/monitor/scan")
                    st.toast(f"Scanned {result['scanned']} symbols · {len(result['new_alerts'])} new alert(s)")
                except Exception as e:
                    st.error(explain_error(e))
            st.rerun()
        st.caption("Flags a stock only when it's well below its 52-week high **and** news coverage is heating up with positive tone. "
                   "A screening aid, not a prediction.")
        shortlist_panel()
        if PUBLIC:
            note("caption", "Background monitoring is off in this demo. Alerts below come from the scan run when the "
                            "demo started (Scan and Snooze are turned off in the public demo).")
        elif DEMO:
            note("caption", "Background monitoring is off in this demo. Alerts below come from the scan run when the "
                            "demo started, or from pressing Scan.")
        if not alerts:
            html(say('<div class="empty"><b>No alerts yet</b>The monitor scans every 30 minutes. Quiet is normal: '
                     "the filter is deliberately strict.</div>",
                     '<div class="empty"><b>No alerts yet</b>'
                     + ("The startup scan raised none." if PUBLIC else "Press Scan to run the news + price check now.")
                     + " Quiet is normal: the filter is deliberately strict.</div>"))
        else:
            with st.container(border=True):
                for a in alerts[:8]:
                    m = a["meta"]
                    with st.container(key=f"hdr-alert-{a['id']}"):
                        fc = st.columns([5, 1])
                    fc[0].markdown('<div class="feed-item">' + ui.badge(m["signal"])
                         + f' <b class="symbol" style="font-size:.95rem">{ui.esc(m["symbol"])}</b>'
                         + (" " + ui.pill("you hold this", "accent", dot=False) if m.get("held") else "")
                         + f'<span class="feed-meta">{ui.esc(relative_time(a.get("created_at")))}</span>'
                         + f'<div style="color:var(--muted);margin-top:.25rem">{ui.esc("; ".join(m.get("reasons") or []))}</div></div>',
                         unsafe_allow_html=True)
                    if fc[1].button("Snooze 7d", key=f"snooze_{a['id']}", disabled=PUBLIC,
                                    help=unless_public(f"Silence {m['symbol']} alerts for 7 days")):
                        try:
                            api_post("/snooze", {"symbol": m["symbol"], "days": 7})
                            st.toast(f"{m['symbol']} snoozed for 7 days.")
                        except Exception as e:
                            st.error(explain_error(e))
                    if (m.get("idea") or {}).get("amount"):
                        with st.expander(f"Suggested amount for {m['symbol']}: {ui.money(m['idea']['amount'], 0)}, why, and the evidence"):
                            idea_card(m["idea"])

    if review and review.get("reviews"):
        symbols = [r["symbol"] for r in review["reviews"]]
        st.write("")
        with st.container(key="hdr-chart"):
            head = st.columns([1, 3])
        head[0].markdown("### Price chart")
        pick = head[1].segmented_control("Holding", symbols, default=symbols[0], key="overview_chart_symbol", label_visibility="collapsed")
        if pick:
            with st.container(border=True):
                chart_for(pick, "overview")

    st.write("")
    with st.expander("Decision log — your track record"):
        st.caption(say("Every decision you logged (Analyze tab), with the real price move since. Not a score you can "
                       "game: bad calls show up here exactly like good ones.",
                       "Every decision you logged (Analyze tab), with the price move since. Demo prices are a fixed "
                       "synthetic series, so moves stay at zero here; in the full app they are real market moves."))
        try:
            log = api_get("/decisions")
        except Exception as e:
            log = None
            st.error(explain_error(e))
        if log:
            tr = log.get("track_record") or {}
            if tr.get("n"):
                st.markdown(ui.kpi(f"{tr['n']} decision(s) ≥1 day old", f"{tr['avg_return_pct']:+.1f}% avg move since",
                                   f"{tr['positive']}/{tr['n']} positive so far",
                                   "good" if tr["avg_return_pct"] > 0 else "warn"), unsafe_allow_html=True)
            rows = log.get("decisions") or []
            if not rows:
                html('<div class="empty"><b>Nothing logged yet</b>'
                     + ("Logging decisions is turned off in the public demo." if PUBLIC
                        else 'Use "Log a decision" on the Analyze tab.') + "</div>")
            else:
                html(ui.table(
                    [("symbol", "Symbol", "text"), ("action", "Action", "badge"), ("amount", "Amount", "money"),
                     ("price", "Price then", "money"), ("now", "Price now", "money"), ("ret", "Move since", "pct"),
                     ("note", "Note", "text"), ("when", "When", "text")],
                    [{"symbol": d["symbol"], "action": d["action"], "amount": d.get("amount_usd"),
                      "price": d.get("price"), "now": d.get("price_now"), "ret": d.get("return_since_pct"),
                      "note": d.get("note") or "", "when": relative_time(d.get("created_at"))} for d in rows]))


# ----------------------------------------------------------------------------- Plan
def allocation_rows(scenario):
    for a in scenario["allocations"]:
        with st.container(border=True):
            c = st.columns([2, 3, 3, 3])
            c[0].markdown(f'<span class="symbol">{ui.esc(a["symbol"])}</span>', unsafe_allow_html=True)
            c[1].markdown(ui.kpi("Add", ui.money(a["dollars"]), f"≈ {a['approx_shares']} sh (if fractional)", "good"), unsafe_allow_html=True)
            c[2].markdown(ui.kpi("Position after", f"{a['pct_of_new_total']:.1f}%", "of total value", "info"), unsafe_allow_html=True)
            c[3].markdown(ui.kpi("Setup score", f"{a['score']:.0f}" if a.get("score") is not None else "—",
                                 "already held" if a["held"] else "new position", "accent"), unsafe_allow_html=True)


def plan_tab():
    st.caption("Looks at what you hold plus your watchlist, and works out where new money would go under your own rules "
               "(position cap, cash reserve, minimum purchase). **Advisory only. Not financial advice.** "
               "The ranking is a setup score, not a return forecast; only add money you can afford to lose.")
    with st.form("plan_form", border=False):
        c = st.columns([2, 2, 1])
        custom = c[0].number_input("Also compare a deposit of ($)", min_value=0.0, value=0.0, step=25.0,
                                   max_value=1_000_000.0 if PUBLIC else None,       # the public demo's input bound
                                   help="Optional extra scenario next to the standard tiers")
        c[1].write("")
        run = c[2].form_submit_button("Build plan", width="stretch")
    if run:
        with st.spinner("Checking each holding and watchlist stock (about a minute the first time)…"):
            try:
                st.session_state["plan"] = api_get("/portfolio/plan", **({"deposit": custom} if custom else {}))
                st.session_state.pop("plan_error", None)
            except Exception as e:
                st.session_state["plan_error"] = explain_error(e)
    if store("plan_error"):
        html('<div class="empty"><b>Can\'t build a plan</b>' + ui.esc(store("plan_error")) + "</div>")
        return
    data = store("plan")
    if not data:
        html('<div class="empty"><b>No plan yet</b>Press Build plan to see which stock is worth adding to, and how much money it takes.</div>')
        return

    verdict, rec, scenarios = data["verdict"], data.get("recommended_deposit"), data["scenarios"]
    by_deposit = {s["deposit"]: s for s in scenarios}
    if verdict == "act_now":
        headline = ui.kpi("Your existing cash is enough", ui.money(by_deposit[0.0]["allocated"]), "can be put to work now", "good")
    elif verdict == "deposit_suggested":
        dep = by_deposit[rec].get("deployment_pct")
        low = dep is not None and dep < 50
        headline = ui.kpi("Suggested deposit", ui.money(rec, 0),
                          f"smallest that makes a purchase worth making · only {dep:.0f}% investable" if low
                          else "smallest amount that makes a purchase worth making", "warn" if low else "good")
    elif verdict == "needs_larger_deposit":
        headline = ui.kpi("No deposit tier is enough", "—", "a bigger deposit, or looser limits, would be needed", "warn")
    else:
        headline = ui.kpi("Nothing qualifies right now", "—", "adding money would not change that", "muted")
    k = st.columns([2, 1, 1, 1])
    k[0].markdown(headline, unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Portfolio value", ui.money(data["total_equity"]), f"source: {data.get('source')}"), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Eligible", len(data["eligible"]), f"of {data['considered']} considered", "accent"), unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Position cap", f"{data['max_position_pct']:.0f}%", f"= {ui.money(data['cap_dollars_now'])} now", "info"), unsafe_allow_html=True)

    st.write("")
    for n in data.get("notes") or []:
        note("warning", n)
    if data.get("cap_fix"):
        cf = data["cap_fix"]
        note("info", f"{cf['symbol']} is {cf['weight_pct']:.0f}% of your portfolio. Getting it under your cap by depositing alone "
                     f"would take about {ui.money(cf['deposit_needed'], 0)}, which is usually unrealistic: trimming is the other lever.")

    if data.get("ideas"):
        st.markdown("### Buy ideas, if you choose to")
        st.caption("Sized from your portfolio and risk rules, not from the cash you have today. Best setups first.")
        for i, idea in enumerate(data["ideas"]):
            with st.expander(f"{idea['symbol']}: " + (f"about {ui.money(idea['amount'], 0)}" if idea.get("amount") else "not sized"), expanded=(i == 0)):
                idea_card(idea)

    if data["eligible"]:
        st.markdown("### Scenarios")
        options = [s["deposit"] for s in scenarios]
        default = rec if rec in options else options[0]
        pick = st.segmented_control("Deposit", options, default=default, key="plan_deposit",
                                    format_func=lambda d: "No deposit" if d == 0 else f"+{ui.money(d, 0)}", label_visibility="collapsed")
        sc = by_deposit.get(pick, by_deposit[default])
        note("caption", f"With {ui.money(sc['deposit'], 0)} added: total {ui.money(sc['new_total'])} · "
                        f"invested {ui.money(sc['allocated'])}"
                        + (f" ({sc['deployment_pct']:.0f}% of the deposit)" if sc.get("deployment_pct") is not None else "")
                        + f" · cash left {ui.money(sc['cash_after'])} (includes your reserve)")
        if sc["allocations"]:
            allocation_rows(sc)
        else:
            html('<div class="empty"><b>No purchase fits this scenario</b>Under your cap and cash reserve nothing reaches the '
                 f'{ui.money(data["min_ticket"], 0)} minimum. Try a larger deposit.</div>')
        for sk in sc["skipped"]:
            st.caption(f"• {sk['symbol']}: {sk['reason']}")

    with st.expander(f"Why not the others ({len(data['blocked'])})"):
        html('<div class="kvs">' + "".join(
            f'<div class="kv"><span>{ui.esc(b["symbol"])}{" · held" if b["held"] else ""}</span><b style="text-align:right;max-width:70%">{ui.esc(b["reason"])}</b></div>'
            for b in data["blocked"]) + "</div>")


# ----------------------------------------------------------------------------- Analyze
def innovation_card(inn):
    """R&D intensity/growth (SEC EDGAR) and research output (OpenAlex); never shows a zero for missing data."""
    st.markdown("### Innovation")
    status = inn.get("status")
    if status == "ok":
        rd, res = inn.get("rd") or {}, inn.get("research") or {}
        html('<div class="kpi-label">Innovation score</div>' + ui.bar(inn["score"] * 100, "accent", f"{inn['score']:.2f}"))
        html(ui.rows([
            ("R&D spend", ui.big_money(rd.get("rd_expense")) if rd else None),
            ("R&D % of revenue", ui.pct(rd.get("rd_intensity_pct"), 1) if rd.get("rd_intensity_pct") is not None else None),
            ("R&D growth (YoY)", ui.pct(rd.get("rd_growth_pct"), 0, signed=True) if rd.get("rd_growth_pct") is not None else None),
            ("R&D growth (3-yr CAGR)", ui.pct(rd.get("rd_cagr_3y_pct"), 0, signed=True) if rd.get("rd_cagr_3y_pct") is not None else None),
            ("Research papers, last year", f"{res['papers_last_year']:,}" if res.get("papers_last_year") is not None else None),
            ("Research trend (vs prior 2 yrs)", ui.pct(res.get("trend_pct"), 0, signed=True) if res.get("trend_pct") is not None else None),
        ]))
        note("caption", "Sources: " + " + ".join({"sec_edgar": "SEC EDGAR", "openalex": "OpenAlex"}.get(x, x) for x in inn.get("sources", []))
             + (f" · matched {', '.join(res['matched_institutions'])}" if res.get("matched_institutions") else ""))
    elif status == "not_applicable":
        html('<div class="empty"><b>Not applicable</b>' + ui.esc("; ".join(inn.get("reasons") or ["no R&D reported"]))
             + "<br>Left out of the score, not counted as zero.</div>")
    else:
        note("caption", f"Innovation data unavailable right now ({inn.get('error', 'source error')}).")


def ml_row_value(ml):
    """The return model's output, worded by how far it can be trusted."""
    if not ml:
        return "not available"
    v = ml["verdict"]
    if v == "skill":
        return f"{ml['excess_pct']:+.1f}% · top {100 - ml['percentile']:.0f}%" if ml["percentile"] >= 50 else f"{ml['excess_pct']:+.1f}% · bottom {ml['percentile']:.0f}%"
    return "no reliable skill (ignored)" if v == "no_skill" else "unconfirmed (ignored)"


def ml_note(ml):
    if not ml:
        return
    if ml["verdict"] == "skill":
        note("caption", f"Expected {ml['horizon_days']}-day return relative to the average stock. Tested on {ml['test_period']} "
                        f"(rank IC {ml['mean_rank_ic']:.2f}, t {ml['ic_t_stat']:.1f}; on unseen stocks {ml['confirmation_ic']:.2f}): the top fifth "
                        f"beat the bottom fifth by about {ml['top_minus_bottom_pct']:.1f} points a month. Modest, favours cheap stocks, "
                        "and is flattered by survivorship bias.")
    else:
        note("caption", f"The return model was tested out of sample and showed no reliable skill (rank IC {ml['mean_rank_ic']:.2f}, "
                        f"t {ml['ic_t_stat']:.1f}), so its number is not shown as a forecast.")


def demo_ticker_hint():
    """In the demo only fictional tickers have data; list them so visitors know what to type."""
    if DEMO:
        note("caption", "Demo tickers (all fictional): " + ", ".join(INSTRUMENTS) + ". Real tickers return no data here.")


def analyze_tab():
    default = say("NVDA", DEMO_DEFAULT_SYMBOL)
    with st.form("analyze_form", border=False):
        c = st.columns([4, 1])
        symbol = c[0].text_input("Ticker", value=store("analyze_symbol", default), label_visibility="collapsed",
                                 placeholder=f"Ticker, e.g. {default}").strip().upper()
        go_ = c[1].form_submit_button("Analyze", width="stretch")
    demo_ticker_hint()
    if go_ and symbol:
        with st.spinner(f"Analyzing {symbol}…"):
            try:
                st.session_state["analysis"] = {"symbol": symbol, "data": api_post("/analyze", {"symbol": symbol})}
                st.session_state["analyze_symbol"] = symbol
                st.session_state.pop("analysis_error", None)
                try:
                    st.session_state["analysis_news"] = api_get(f"/news/{symbol}")
                except Exception:
                    st.session_state["analysis_news"] = None
            except Exception as e:
                st.session_state["analysis_error"] = explain_error(e)
    if store("analysis_error"):
        st.error(store("analysis_error"))
    res = store("analysis")
    if not res:
        html('<div class="empty"><b>Pick a ticker</b>Get a full read: score, verdict, price trajectory, Linux-ecosystem footprint, '
             "news trend and what it means for your portfolio.</div>")
        return

    r, symbol = res["data"], res["symbol"]
    if r.get("recommendation") in ("UNKNOWN", "ERROR"):
        html(f'<div class="empty"><b>{ui.esc(symbol)} can\'t be assessed</b>{ui.esc(r.get("error") or "Not enough data.")}<br>'
             "No recommendation is given rather than a guess.</div>")
        return
    opp = r.get("opportunity") or {}
    fin, linux = r.get("financial_data") or {}, r.get("linux_data") or {}
    news = store("analysis_news") or {}

    hero = st.columns([2, 3], gap="large")
    with hero[0]:
        with st.container(border=True):
            html(f'<span class="symbol" style="font-size:1.6rem">{ui.esc(symbol)}</span> '
                 f'<span class="feed-meta">{ui.esc(r.get("company_name"))}</span>')
            html(ui.badge(r.get("recommendation") or "UNKNOWN") + " " + ui.badge(opp.get("verdict") or "NO DATA"))
            st.write("")
            html('<div class="kpi-label">Investment score</div>'
                 + ui.bar((r.get("score") or 0) * 100, ui.kind_for(r.get("recommendation"), "info"), f"{(r.get('score') or 0):.2f} / 1.00"))
            missing = (r.get("score_basis") or {}).get("missing") or []
            if missing:
                st.caption("Score excludes " + " and ".join(m.replace("_", " ") for m in missing)
                           + " (data unavailable), so it rests on the remaining components.")
            st.write("")
            html('<div class="kpi-label">Opportunity score</div>'
                 + ui.bar(opp.get("opportunity_score"), ui.kind_for(opp.get("verdict"), "info")))
            st.write("")
            html(ui.rows([
                ("Price", ui.money(opp.get("latest_price"))),
                ("ML view (vs average stock)", ml_row_value(r.get("ml"))),
            ]))
            ml_note(r.get("ml"))
    with hero[1]:
        with st.container(border=True):
            chart_for(symbol, "analyze")

    cols = st.columns(3, gap="medium")
    with cols[0]:
        with st.container(border=True):
            st.markdown("### Financials")
            pe = fin.get("pe_ratio")
            html(ui.rows([
                ("Market cap", ui.big_money(fin.get("market_cap"))), ("P/E", f"{pe:.1f}" if isinstance(pe, (int, float)) else None),
                ("Revenue growth", ui.pct(fin.get("revenue_growth"), scale=100, signed=True)),
                ("1-year return", ui.pct(fin.get("one_year_return_pct"), signed=True)),
                ("Off 52-week high", ui.pct((opp.get("valuation") or {}).get("off_52w_high_pct"), signed=True)),
            ]))
    if not r.get("linux_lens"):
        with cols[1]:
            with st.container(border=True):
                st.markdown("### Technical setup")
                t = opp.get("technical") or {}
                rsi = t.get("rsi_14")
                html(ui.rows([
                    ("RSI (14)", f"{rsi:.0f}" if isinstance(rsi, (int, float)) else None),
                    ("MACD momentum", None if t.get("macd_hist") is None else ("positive" if t["macd_hist"] > 0 else "negative")),
                    ("Bullish MACD cross", None if t.get("macd_bullish_cross") is None else ("yes" if t["macd_bullish_cross"] else "no")),
                    ("Above 50-day average", None if t.get("above_50d_ma") is None else ("yes" if t["above_50d_ma"] else "no")),
                    ("Volume vs average", None if t.get("volume_ratio") is None else f"{t['volume_ratio']:.1f}x"),
                ]))
                vo = r.get("volume_outlook") or {}
                if vo.get("status") == "ok":
                    html(ui.rows([("Volume outlook", vo["level"])]))
                    for sig in vo["signals"]:
                        st.caption("• " + sig)
                    st.caption(vo["caveat"])
                pb = t.get("bollinger_pct_b")
                html('<div class="kpi-label" style="margin-top:.5rem">Position in Bollinger band</div>'
                     + ui.bar(None if pb is None else pb * 100, "accent", None if pb is None else f"{pb * 100:.0f}%"))
    else:
        with cols[1]:
            with st.container(border=True):
                st.markdown("### Linux footprint")
                src_status = r.get("data_source_status") or {}
                down = [n.replace("_", " ") for n in ("github", "linux_kernel", "patents") if src_status.get(n) not in (None, "ok")]
                kc = (linux.get("kernel_contributions") or {}).get("commits_last_12m")
                gh = (linux.get("github_activity") or {}).get("recent_commits")
                pat = (linux.get("patent_filings") or {}).get("linux_related_patents")
                rel = (linux.get("market_position") or {}).get("ecosystem_relevance_score")
                # A failed source is "unavailable", never a zero: an empty result must not look like a real one.
                html(ui.rows([
                    ("Kernel commits (12m)", "unavailable" if "linux kernel" in down else (f"{kc:,}" if isinstance(kc, (int, float)) else None)),
                    ("GitHub recent commits", "unavailable" if "github" in down else gh),
                    ("Linux-related patents", "unavailable" if "patents" in down else pat),
                ]))
                if len(down) == 3:
                    st.caption("No Linux data sources responded, so this stock's score has no Linux component.")
                elif down:
                    st.caption(f"Partial data: {', '.join(down)} unavailable.")
                html('<div class="kpi-label" style="margin-top:.5rem">Ecosystem relevance</div>'
                     + ui.bar(None if (rel is None or len(down) == 3) else rel * 100, "accent",
                              "n/a" if (rel is None or len(down) == 3) else f"{rel:.2f}"))
    with cols[2]:
        with st.container(border=True):
            st.markdown("### News & trend")
            if news.get("status") in ("ok", "empty"):
                buzz_gauge(news.get("buzz_score"), 130)
                html(ui.badge(news.get("trend", "STEADY"))
                     + f' <span class="feed-meta">tone {news.get("average_sentiment", 0):+.2f} · {news.get("headline_count", 0)} headlines</span>')
            else:
                st.caption("News unavailable right now.")

    with st.container(border=True):
        st.markdown("### Log a decision")
        st.caption(say("Records what you decided — never an order. Later, this shows the real price move since, good calls and bad calls alike.",
                       "Records what you decided — never an order. In the full app it later shows the real price move "
                       "since; demo prices are fixed, so here it only shows the log working."))
        if PUBLIC:
            st.caption("Logging decisions, the watchlist and custom alerts are turned off in the public demo. "
                       "Run the demo locally (./start_demo.sh) to try them.")
        dc = st.columns([1, 1, 2, 1])
        action = dc[0].selectbox("Action", ["BUY", "HOLD", "SKIP", "TRIM"], key="dec_action", disabled=PUBLIC)
        amount = dc[1].number_input("Amount ($)", min_value=0.0, value=0.0, step=5.0, key="dec_amount", disabled=PUBLIC)
        note = dc[2].text_input("Note (optional)", key="dec_note", placeholder="why you made this call", disabled=PUBLIC)
        if dc[3].button("Log it", key="dec_log", width="stretch", disabled=PUBLIC,
                        help=unless_public("Record this decision (never an order)")):
            try:
                api_post("/decisions", {"symbol": symbol, "action": action,
                                        "amount_usd": amount or None, "note": note or None,
                                        "score": r.get("score"), "price": opp.get("latest_price")})
                st.toast(f"Logged: {action} {symbol}")
            except Exception as e:
                st.error(explain_error(e))
        wc = st.columns([1, 3])
        if wc[0].button("+ Watchlist", key="analyze_watchlist", width="stretch", disabled=PUBLIC,
                        help=unless_public(f"Add {symbol} to your watchlist")):
            try:
                api_post("/watchlist", {"symbol": symbol})
                st.toast(f"Added {symbol} to your watchlist.")
            except Exception as e:
                st.error(explain_error(e))
        with st.expander(f"Set your own price/volume alert for {symbol}"):
            rc = st.columns([1, 1, 1])
            kind = rc[0].selectbox("Alert when", ["price_below", "price_above", "volume_x"], key="rule_kind", disabled=PUBLIC,
                                   format_func=lambda k: {"price_below": "price drops below", "price_above": "price rises above",
                                                          "volume_x": "volume is at least (x normal)"}[k])
            default_t = opp.get("latest_price") or 10.0
            threshold = rc[1].number_input("Threshold", min_value=0.01, disabled=PUBLIC,
                                           value=float(default_t if kind != "volume_x" else 2.0), key="rule_threshold")
            if rc[2].button("Add alert", key="rule_add", width="stretch", disabled=PUBLIC,
                            help=unless_public("Fires once, then clears itself")):
                try:
                    api_post("/alert-rules", {"symbol": symbol, "kind": kind, "threshold": threshold})
                    st.toast(f"Alert set for {symbol}. Fires once, then clears itself.")
                except Exception as e:
                    st.error(explain_error(e))

    inn = r.get("innovation")
    lower = st.columns(3 if inn else 2, gap="medium")
    with lower[0]:
        with st.container(border=True):
            st.markdown("### Why it scores this way")
            html(ui.reasons(opp.get("reasons") or ["No opportunity reasoning available."]))
    if inn:
        with lower[1]:
            with st.container(border=True):
                innovation_card(inn)
    with lower[-1]:
        with st.container(border=True):
            st.markdown("### Fit with your portfolio")
            portfolio_fit(symbol)

    src = r.get("data_source_status") or {}
    if src:
        html("".join(ui.pill(k.replace("_", " "), "good" if v == "ok" else ("muted" if v == "not_applicable" else "warn"))
                     for k, v in src.items()))
    with st.expander("Raw analysis JSON"):
        st.json(r)


# ----------------------------------------------------------------------------- Scout
def scout_tab():
    st.caption(say("Scans the S&P 400/600 (small/mid-cap) universe for stocks well off their 52-week high with a setup that "
                   "suggests demand may be returning. The first run scans hundreds of symbols and takes a few minutes.",
                   "Scans a universe for stocks well off their 52-week high with a setup that suggests demand may be "
                   "returning. In the demo the universe is 30 fictional small/mid-caps standing in for the S&P 400/600."))
    with st.form("scout_form", border=False):
        c = st.columns([1, 1, 1, 1])
        limit = c[0].number_input("Show top", min_value=3, max_value=30, value=10)
        cap = c[1].number_input("Max market cap ($B)", min_value=0.5, max_value=50.0, value=10.0)
        off = c[2].number_input("Min % off 52-week high", min_value=5.0, max_value=60.0, value=15.0)
        c[3].write("")
        run = c[3].form_submit_button("Scout", width="stretch")
    if run:
        with st.spinner("Scanning the universe…"):
            try:
                st.session_state["scout"] = api_get("/scout", limit=int(limit), max_market_cap=cap * 1e9, min_off_high_pct=off)
                st.session_state.pop("scout_error", None)
            except Exception as e:
                st.session_state["scout_error"] = explain_error(e)
    if store("scout_error"):
        st.error(store("scout_error"))
    data = store("scout")
    if not data:
        html('<div class="empty"><b>No scan yet</b>Set your filters and press Scout.</div>')
        return
    picks = data.get("picks", [])
    st.caption(f"Scanned {data['universe_size']} symbols · {data['candidates_found']} matched the filters · showing {len(picks)}")
    if not picks:
        html('<div class="empty"><b>No matches</b>Loosen the filters (lower the % off high or raise the market-cap ceiling).</div>')
        return

    html(ui.table(
        [("symbol", "Symbol", "text"), ("company", "Company", "text"), ("score", "Score", "bar"), ("verdict", "Verdict", "badge"),
         ("off", "Off high", "pct"), ("cap", "Mkt cap", "cap")],
        [{"symbol": p["symbol"], "company": p.get("company_name"), "score": p.get("opportunity_score"), "verdict": p.get("verdict"),
          "off": p.get("off_52w_high_pct"), "cap": p.get("market_cap")} for p in picks]))
    st.write("")
    chosen = st.segmented_control("Inspect", [p["symbol"] for p in picks], default=picks[0]["symbol"], key="scout_pick")
    pick = next((p for p in picks if p["symbol"] == chosen), picks[0])
    st.markdown(f"### {pick['symbol']} — details")
    d = st.columns([3, 2], gap="medium")
    with d[0]:
        with st.container(border=True):
            chart_for(pick["symbol"], "scout")
    with d[1]:
        with st.container(border=True):
            head = st.columns([3, 2])
            head[0].markdown(ui.badge(pick.get("verdict") or "NO DATA") + f' <span class="feed-meta">{ui.esc(pick.get("company_name"))}</span>',
                             unsafe_allow_html=True)
            if head[1].button("+ Watchlist", key=f"wl_{pick['symbol']}", width="stretch", disabled=PUBLIC,
                              help=unless_public(f"Add {pick['symbol']} to your watchlist")):
                try:
                    api_post("/watchlist", {"symbol": pick["symbol"]})
                    st.toast(f"Added {pick['symbol']} to your watchlist — "
                             + say("the monitor will track it too.", "the Scan button will include it."))
                except Exception as e:
                    st.error(explain_error(e))
            st.markdown("**Why it's flagged**")
            html(ui.reasons(pick.get("reasons") or []))
        with st.container(border=True):
            st.markdown("**Fit with your portfolio**")
            portfolio_fit(pick["symbol"])


# ----------------------------------------------------------------------------- Chat
CHAT_STARTERS = ["Is anything I own worth adding to, or too concentrated?", "What's your read on NVDA?",
                 "Which of my watchlist stocks has the best setup right now?", "Set an alert if ONDS drops below $5"]


def chat_tab():
    try:
        cs = api_get("/chat/status")
    except Exception as e:
        st.error(explain_error(e))
        return
    if DEMO or cs.get("disabled") == "demo":
        html('<div class="empty"><b>Chat is turned off in this demo</b>' + ui.esc(cs.get("detail") or (
             "Chat is turned off in this public demo, so no conversation is ever sent to a hosted language model."))
             + " It can look up analysis, news, the portfolio and position sizes, and add watchlist items or alerts "
               "when asked. It has no tool that places an order.</div>")
        return
    if not cs.get("configured"):
        html('<div class="empty"><b>Chat model not set up yet</b>Add a key to <code>.env</code> and restart: '
             '<code>HF_TOKEN=hf_...</code> (Hugging Face, default model Llama-3.1-8B) or point <code>CHAT_BASE_URL</code> / '
             '<code>CHAT_MODEL</code> at any OpenAI-compatible endpoint, such as a local Ollama '
             '(<code>http://localhost:11434/v1</code>).</div>')
        return
    st.caption(f"Model: {cs['model']}. It answers only from this app's own tools (analysis, news, your portfolio) and can add "
               "watchlist items, set alerts and log decisions when you ask. It can't place orders. Check its answers against "
               "the tool calls listed under each reply.")
    history = st.session_state.setdefault("chat", [])
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"].replace("$", "\\$"))
            if m.get("tool_calls"):
                with st.expander(f"Looked up ({len(m['tool_calls'])})"):
                    for c in m["tool_calls"]:
                        st.markdown(f"**{c['name']}** `{json.dumps(c['args'])}`")
                        st.json(c["result"], expanded=False)
    if not history:
        picked = st.segmented_control("Try asking", CHAT_STARTERS, key="chat_starter")
    else:
        picked = None
        if st.button("Clear chat", key="chat_clear"):
            st.session_state["chat"] = []
            st.rerun()
    prompt = st.chat_input("Ask about a stock, your portfolio, or set an alert…") or picked
    if prompt:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt.replace("$", "\\$"))
        with st.chat_message("assistant"):
            with st.spinner("Looking things up…"):
                try:
                    out = api_post("/chat", {"messages": [{"role": m["role"], "content": m["content"]} for m in history]}, timeout=1000)
                    history.append({"role": "assistant", "content": out["reply"], "tool_calls": out.get("tool_calls") or []})
                except Exception as e:
                    history.pop()
                    st.error(explain_error(e))
                    return
        st.rerun()


# ----------------------------------------------------------------------------- News
def news_tab():
    default = say("NVDA", DEMO_DEFAULT_SYMBOL)
    with st.form("news_form", border=False):
        c = st.columns([4, 1])
        symbol = c[0].text_input("Ticker", value=store("news_symbol", default), label_visibility="collapsed",
                                 placeholder=f"Ticker, e.g. {default}").strip().upper()
        go_ = c[1].form_submit_button("Scan the wire", width="stretch")
    if DEMO:
        note("caption", "Headlines in the demo are generated for fictional companies; there are no articles to open. "
                        "Tone and coverage are scored by the same code the full app runs on real feeds.")
    demo_ticker_hint()
    if go_ and symbol:
        with st.spinner("Pulling headlines…"):
            try:
                st.session_state["news"] = {"symbol": symbol, "data": api_get(f"/news/{symbol}")}
                st.session_state["news_symbol"] = symbol
                st.session_state.pop("news_error", None)
            except Exception as e:
                st.session_state["news_error"] = explain_error(e)
    if store("news_error"):
        st.error(store("news_error"))
    res = store("news")
    if not res:
        html('<div class="empty"><b>Pick a ticker</b>See recent headlines with tone, and whether coverage is heating up or cooling off.</div>')
        return
    data = res["data"]
    if data.get("status") not in ("ok", "empty"):
        st.error(f"News source unavailable: {data.get('error', 'unknown error')}")
        return

    top = st.columns([2, 3], gap="medium")
    with top[0]:
        with st.container(border=True):
            st.markdown("### Buzz")
            buzz_gauge(data.get("buzz_score"))
            html(ui.badge(data.get("trend", "STEADY")))
            if data.get("method") == "tone_only":
                st.caption("Not enough dated headlines to measure coverage volume; this reads tone only.")
    with top[1]:
        with st.container(border=True):
            st.markdown("### Coverage")
            html(ui.rows([
                ("Headlines", data.get("headline_count")), ("Average tone", f"{data.get('average_sentiment', 0):+.2f}"),
                ("Recent tone", f"{data.get('recent_sentiment', 0):+.2f}"), ("Older tone", f"{data.get('older_sentiment', 0):+.2f}"),
                ("Headlines, last 24h", data.get("articles_24h") if data.get("articles_24h") is not None else "unknown"),
                ("A typical day", f"{data['baseline_per_day']:.1f}" if data.get("baseline_per_day") is not None else "unknown"),
                ("Today vs typical", f"{data['coverage_ratio']:.1f}x" if data.get("coverage_ratio") is not None else "unknown"),
                ("Source", data.get("source")),
            ]))
    st.markdown("### Signal feed")
    with st.container(border=True):
        items = []
        for h in data.get("headlines", [])[:30]:
            tone = h.get("sentiment", 0.0)
            kind = "good" if tone > 0.1 else ("bad" if tone < -0.1 else "muted")
            items.append('<div class="feed-item">' + ui.pill(f"{tone:+.2f}", kind, dot=False) + " "
                         + ui.link(h.get("title") or "(untitled)", h.get("link"))
                         + (f'<span class="feed-meta">{ui.esc(h.get("source"))}</span>' if h.get("source") else "") + "</div>")
        html("".join(items) or '<div class="empty">No headlines found.</div>')


# ----------------------------------------------------------------------------- main
from src.demo_data import cache_root

THEME_FILE = os.path.join(cache_root(), "theme.txt")


def load_saved_theme():
    if is_demo_mode():
        return None                                   # demo: the theme lives in the browser session and ?theme= only
    try:
        return read_cache_text(Path(THEME_FILE)).strip()
    except (OSError, UnicodeDecodeError):
        return None


def save_theme(key):
    """Remember the theme choice across restarts (full app only).

    The demo keeps no state on disk: there the choice lives in the browser session (and the ?theme= URL
    parameter), so nothing is written.  In the full app a storage failure (read-only or full disk, missing
    permission) only loses a preference, so it is reported and the page keeps working.
    """
    if is_demo_mode():
        return
    try:
        atomic_write_text(Path(THEME_FILE), key)
    except OSError as exc:
        print(f"[dashboard] theme choice not saved ({type(exc).__name__}: {exc.strerror or exc})", file=sys.stderr)


def main():
    global T, DEMO, PUBLIC
    # "auto": expanded on desktop, collapsed on phones (where an open sidebar covers the page and its demo notice).
    st.set_page_config(page_title=say("StockHelp//101", "StockHelp//101 · Demo"), layout="wide", page_icon="🐧",
                       initial_sidebar_state="auto")
    st.session_state["_run_cache"] = {}
    mode = backend_mode()
    if is_demo_mode() and mode == "live":
        st.error("Configuration error: this dashboard runs in demo mode but its API serves live data. "
                 "Refusing to show live data under demo labels. Start both with ./start_demo.sh.")
        st.stop()
    api_public = bool((backend_health() or {}).get("public"))
    if is_public_mode() and mode is not None and not api_public:
        st.error("Configuration error: this dashboard is the read-only public demo but its API accepts changes. "
                 "Start the API with DEMO_PUBLIC=true as well.")
        st.stop()
    DEMO = is_demo_mode() or mode == "demo"
    PUBLIC = is_public_mode() or (DEMO and api_public)
    # Choice order: the picker (session), then ?theme= in the URL, then the last saved choice, then the default.
    chosen = ui.resolve_theme(st.session_state.get("theme"), ui.resolve_theme(st.query_params.get("theme"), load_saved_theme()))
    T = ui.get_theme(chosen)
    if st.session_state.get("theme") == chosen and load_saved_theme() != chosen:
        save_theme(chosen)
    st.query_params["theme"] = chosen
    html(ui.css(chosen))
    sidebar()
    html(ui.brand(T))
    html('<p class="tagline">Financial signal · price setup · news trend · what it means for your portfolio.</p>')
    if DEMO:
        html(ui.demo_banner())
    if PUBLIC:
        st.caption("Read-only public demo: explore, analyze and plan freely (try a deposit amount on the Plan tab). "
                   "Saving, scanning and logging are turned off so every visitor sees the same sample data.")

    tab_overview, tab_plan, tab_analyze, tab_scout, tab_news, tab_chat = st.tabs(
        ["Overview", "Plan", "Analyze", "Scout", "News", say("Chat", "Chat (off)")])
    with tab_overview:
        overview_tab()
    with tab_plan:
        plan_tab()
    with tab_analyze:
        analyze_tab()
    with tab_scout:
        scout_tab()
    with tab_news:
        news_tab()
    with tab_chat:
        chat_tab()


if __name__ == "__main__":
    main()
