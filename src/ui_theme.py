"""
Dashboard design system: themes (palette, fonts, CSS) and small HTML helpers.

Every helper escapes its inputs.  Headlines, company names and reasons come from
external sources, so nothing is interpolated into HTML unescaped.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# The semantic kinds a badge, pill, KPI or meter can have.  Colours come from the active theme (CSS variables).
KINDS = ("good", "info", "warn", "bad", "accent", "muted")

# Verdict text -> kind, so every screen colours the same word the same way.
VERDICT_KIND = {
    "BUY": "good", "ADD": "good", "STRONG": "good", "STRONG SETUP": "good", "SETUP": "good",
    "WATCH": "warn", "HOLD": "muted", "NEUTRAL": "muted", "STEADY": "muted", "WEAK": "warn",
    "SELL": "bad", "REVIEW": "warn", "AVOID / OVERBOUGHT": "bad", "COOLING OFF": "bad",
    "HEATING UP": "good", "UNKNOWN": "muted", "NO DATA": "muted", "ERROR": "bad",
}


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def kind_for(text: Optional[str], default: str = "muted") -> str:
    return VERDICT_KIND.get((text or "").upper(), default)


def badge(text, kind: Optional[str] = None) -> str:
    kind = kind if kind in KINDS else kind_for(text)
    return f'<span class="badge b-{kind}">{esc(text)}</span>'


def pill(text, kind: str = "muted", dot: bool = True) -> str:
    kind = kind if kind in KINDS else "muted"
    return f'<span class="pill p-{kind}">{"<i></i>" if dot else ""}{esc(text)}</span>'


def kpi(label, value, sub=None, kind: Optional[str] = None) -> str:
    kind = kind if kind in KINDS else "info"
    sub_html = f'<div class="kpi-sub">{esc(sub)}</div>' if sub not in (None, "") else ""
    return (f'<div class="kpi k-{kind}"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div>{sub_html}</div>')


def bar(pct: Optional[float], kind: str = "info", label: Optional[str] = None) -> str:
    """Horizontal meter; pct is clamped to 0-100, None renders an empty 'n/a' meter."""
    kind = kind if kind in KINDS else "info"
    width = 0 if pct is None else max(0.0, min(100.0, float(pct)))
    text = esc(label) if label is not None else ("n/a" if pct is None else f"{width:.0f}")
    return (f'<div class="meter"><div class="meter-fill m-{kind}" style="width:{width:.1f}%"></div>'
            f'<span class="meter-text">{text}</span></div>')


def safe_url(url) -> Optional[str]:
    """Only http(s) links; anything else (javascript:, data:) is dropped."""
    url = (url or "").strip()
    return url if url.lower().startswith(("http://", "https://")) else None


def link(text, url) -> str:
    safe = safe_url(url)
    return f'<a href="{esc(safe)}" target="_blank" rel="noopener noreferrer">{esc(text)}</a>' if safe else esc(text)


def rows(pairs) -> str:
    """Key/value list for a card; values of None show an em dash."""
    body = "".join(
        f'<div class="kv"><span>{esc(k)}</span><b>{esc("—" if v in (None, "") else v)}</b></div>' for k, v in pairs
    )
    return f'<div class="kvs">{body}</div>'


def reasons(items) -> str:
    """Bulleted list, tightly spaced, for a card's reasons."""
    return '<ul class="reasons">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>" if items else ""


def html_dollars(markup: str) -> str:
    """Streamlit renders text between two $ signs as LaTeX, even inside HTML.  Use the entity instead."""
    return markup.replace("$", "&#36;")


def md_dollars(text: str) -> str:
    """Escape $ for st.caption/st.warning/st.info, which are markdown (and so LaTeX-aware)."""
    return text.replace("$", "\\$")


def money(value, digits: int = 2) -> str:
    try:
        return f"${float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def big_money(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(v) >= div:
            return f"${v / div:,.1f}{suffix}"
    return f"${v:,.0f}"


def pct(value, digits: int = 1, signed: bool = False, scale: float = 1.0) -> str:
    try:
        v = float(value) * scale
    except (TypeError, ValueError):
        return "—"
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"




# ----------------------------------------------------------------------------- themes
@dataclass(frozen=True)
class Theme:
    key: str
    label: str
    dark: bool
    tokens: Dict[str, str]          # CSS variables (colours, fonts, shape)
    chart: Dict[str, str]           # Plotly colours
    fonts_url: str
    brand_mark: str = ""            # small glyph beside the brand (e.g. a hanko seal)
    eyebrow: str = ">> UPLINK ESTABLISHED"
    extra_css: str = ""


_JP_FONTS = ("https://fonts.googleapis.com/css2?family=Shippori+Mincho:wght@500;700&family=Noto+Sans+JP:wght@400;500;700"
             "&family=IBM+Plex+Mono:wght@400;500&display=swap")

_SEIGAIHA = ("url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='56' height='28' viewBox='0 0 56 28'>"
             "<g fill='none' stroke='%23000' stroke-opacity='0.045' stroke-width='1'>"
             "<circle cx='14' cy='28' r='6'/><circle cx='14' cy='28' r='11'/><circle cx='14' cy='28' r='16'/>"
             "<circle cx='42' cy='28' r='6'/><circle cx='42' cy='28' r='11'/><circle cx='42' cy='28' r='16'/>"
             "<circle cx='28' cy='14' r='6'/><circle cx='28' cy='14' r='11'/><circle cx='28' cy='14' r='16'/>"
             "<circle cx='0' cy='14' r='6'/><circle cx='0' cy='14' r='11'/><circle cx='56' cy='14' r='6'/><circle cx='56' cy='14' r='11'/>"
             "</g></svg>\")")

_JAPAN_EXTRA = """
h3::before { content:""; display:inline-block; width:.42em; height:.42em; background:var(--accent2); margin-right:.55em;
  transform:rotate(45deg) translateY(-.1em); }
.seal { display:inline-flex; align-items:center; justify-content:center; width:1.85rem; height:1.85rem; border-radius:3px;
  background:var(--accent2); color:var(--on-accent); font-family:'Shippori Mincho',serif; font-weight:700; font-size:1.05rem; margin-right:.2rem; }
.brand h1 { letter-spacing:.12em; }
"""

_ARCADE_EXTRA = """
h1, h2, h3, h4, .kpi-label, .badge, [data-testid^="stBaseButton"], .stTabs [data-baseweb="tab"] p { font-family:'Press Start 2P','Nunito',monospace !important; }
h1 { font-size:1.05rem !important; line-height:1.6 !important; } h3 { font-size:.85rem !important; line-height:1.8 !important; }
.kpi-value, .symbol, .kv b, .meter-text { font-family:'VT323',monospace !important; font-size:1.55rem; font-weight:400; }
.kv b { font-size:1.25rem; } .meter-text { font-size:1.05rem; } .kpi-value { font-size:2.1rem; }
.kpi, [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"], .empty, .tbl-wrap, .badge, .pill {
  border:2px solid var(--line) !important; box-shadow:4px 4px 0 var(--line); border-radius:4px !important; }
.badge, .pill { box-shadow:2px 2px 0 var(--line); }
[data-testid^="stBaseButton"] { border:2px solid var(--line) !important; box-shadow:3px 3px 0 var(--line); border-radius:4px !important;
  font-size:.6rem !important; }
[data-testid^="stBaseButton"]:active { box-shadow:none; transform:translate(3px,3px); }
.meter { border:2px solid var(--line); border-radius:2px; height:22px; }
.meter::after { content:""; position:absolute; inset:0; background:repeating-linear-gradient(90deg, transparent 0 9px, var(--surface) 9px 11px); pointer-events:none; }
.eyebrow { font-family:'Press Start 2P',monospace; font-size:.55rem; }
"""

THEMES: Dict[str, Theme] = {
    "washi": Theme(
        "washi", "和 Washi", False,
        tokens={"bg": "#f4efe4", "bg2": "#efe8d8", "surface": "#fbf8f1", "surface2": "#efe8d8", "line": "#d8cdb6", "track": "#e6dcc6",
                "text": "#2b2723", "muted": "#6b6357", "accent": "#2f4a7d", "on-accent": "#ffffff", "accent2": "#a83722",
                "good": "#376328", "warn": "#7a560f", "bad": "#a8321f", "info": "#2a6280", "radius": "10px",
                "shadow": "0 1px 2px rgba(60,45,20,.08)",
                "font-h": "'Shippori Mincho','Noto Serif JP',serif", "font-b": "'Noto Sans JP','Segoe UI',system-ui,sans-serif",
                "font-m": "'IBM Plex Mono',ui-monospace,monospace", "pattern": _SEIGAIHA},
        chart={"up": "#376328", "down": "#a83722", "ma50": "#2f4a7d", "ma200": "#b8862b", "rsi": "#7a4e7e",
               "grid": "rgba(60,50,30,.10)", "text": "#2b2723", "template": "plotly_white", "gauge_bg": "rgba(60,50,30,.06)",
               "gauge_low": "rgba(168,50,31,.18)", "gauge_mid": "rgba(107,99,87,.14)", "gauge_high": "rgba(63,111,47,.20)"},
        fonts_url=_JP_FONTS, brand_mark="株", eyebrow="市場レーダー · MARKET RADAR", extra_css=_JAPAN_EXTRA),
    "arcade": Theme(
        "arcade", "🕹 Arcade", False,
        tokens={"bg": "#e9f0d6", "bg2": "#dfe9c4", "surface": "#f7fbea", "surface2": "#dfe9c4", "line": "#37542f", "track": "#cbd9ad",
                "text": "#1f3520", "muted": "#4f6a48", "accent": "#2f6b2f", "on-accent": "#ffffff", "accent2": "#a34608",
                "good": "#256a25", "warn": "#7f5300", "bad": "#b02a1a", "info": "#1b6a86", "radius": "4px", "shadow": "none",
                "font-h": "'Press Start 2P','Nunito',monospace", "font-b": "'Nunito','Segoe UI',system-ui,sans-serif",
                "font-m": "'VT323',ui-monospace,monospace", "pattern": "none"},
        chart={"up": "#256a25", "down": "#b02a1a", "ma50": "#a34608", "ma200": "#1b6a86", "rsi": "#7b3f98",
               "grid": "rgba(55,84,47,.14)", "text": "#1f3520", "template": "plotly_white", "gauge_bg": "rgba(55,84,47,.08)",
               "gauge_low": "rgba(176,42,26,.20)", "gauge_mid": "rgba(79,106,72,.16)", "gauge_high": "rgba(43,122,43,.22)"},
        fonts_url="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Nunito:wght@500;700&family=VT323&display=swap",
        brand_mark="▶", eyebrow="▶ PRESS START", extra_css=_ARCADE_EXTRA),
    "daylight": Theme(
        "daylight", "☀ Daylight", False,
        tokens={"bg": "#f5f6f8", "bg2": "#eef0f3", "surface": "#ffffff", "surface2": "#f0f2f5", "line": "#dfe3e8", "track": "#e6e9ee",
                "text": "#1c2530", "muted": "#5b6675", "accent": "#2456c7", "on-accent": "#ffffff", "accent2": "#0b6580",
                "good": "#137232", "warn": "#855800", "bad": "#b42318", "info": "#0e6a8a", "radius": "10px",
                "shadow": "0 1px 2px rgba(20,30,50,.06)",
                "font-h": "'Inter','Segoe UI',system-ui,sans-serif", "font-b": "'Inter','Segoe UI',system-ui,sans-serif",
                "font-m": "'JetBrains Mono',ui-monospace,monospace", "pattern": "none"},
        chart={"up": "#137232", "down": "#b42318", "ma50": "#2456c7", "ma200": "#855800", "rsi": "#6d28d9",
               "grid": "rgba(20,30,50,.08)", "text": "#1c2530", "template": "plotly_white", "gauge_bg": "rgba(20,30,50,.05)",
               "gauge_low": "rgba(180,35,24,.16)", "gauge_mid": "rgba(91,102,117,.14)", "gauge_high": "rgba(23,128,61,.18)"},
        fonts_url=("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500"
                   "&display=swap"), eyebrow="MARKET RADAR"),
    "sumi": Theme(
        "sumi", "🌙 Sumi (night)", True,
        tokens={"bg": "#1c1e23", "bg2": "#1a1c20", "surface": "#24272d", "surface2": "#2d3138", "line": "#3b4048", "track": "#343941",
                "text": "#e6e1d6", "muted": "#b4afa4", "accent": "#86a8d8", "on-accent": "#14171c", "accent2": "#f08d76",
                "good": "#9cc07f", "warn": "#dcb257", "bad": "#ec8b7b", "info": "#7fb2c9", "radius": "10px", "shadow": "none",
                "font-h": "'Shippori Mincho','Noto Serif JP',serif", "font-b": "'Noto Sans JP','Segoe UI',system-ui,sans-serif",
                "font-m": "'IBM Plex Mono',ui-monospace,monospace", "pattern": "none"},
        chart={"up": "#9cc07f", "down": "#ec8b7b", "ma50": "#dcb257", "ma200": "#86a8d8", "rsi": "#c39bd3",
               "grid": "rgba(255,255,255,.07)", "text": "#e6e1d6", "template": "plotly_dark", "gauge_bg": "rgba(255,255,255,.05)",
               "gauge_low": "rgba(236,139,123,.22)", "gauge_mid": "rgba(163,158,147,.16)", "gauge_high": "rgba(156,192,127,.22)"},
        fonts_url=_JP_FONTS, brand_mark="株", eyebrow="市場レーダー · MARKET RADAR", extra_css=_JAPAN_EXTRA),
}
DEFAULT_THEME = "washi"


def get_theme(key: Optional[str]) -> Theme:
    return THEMES.get(key or "", THEMES[DEFAULT_THEME])


def resolve_theme(requested: Optional[str], saved: Optional[str] = None) -> str:
    """URL choice wins, then the last saved choice, then the default.  Unknown names are ignored."""
    for candidate in (requested, saved):
        if candidate in THEMES:
            return candidate
    return DEFAULT_THEME


# ----------------------------------------------------------------------------- contrast (WCAG)
def _channel(v: int) -> float:
    c = v / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two #rrggbb colours (1 to 21; 4.5+ is the AA bar for body text)."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# ----------------------------------------------------------------------------- stylesheet
BASE_CSS = """
html, body, [class*="css"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], p, li, label, span
  { font-family:var(--font-b); }
html, body, [data-testid="stMarkdownContainer"], p, li, label { font-size:1.02rem; color:var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color:var(--muted) !important; font-size:.93rem; opacity:1 !important; }
.stApp { background:var(--pattern), linear-gradient(180deg, var(--bg), var(--bg2)); background-color:var(--bg); color:var(--text); }

header[data-testid="stHeader"] { background:transparent; }
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display:none; }
::selection { background:color-mix(in srgb, var(--accent) 30%, transparent); }

h1,h2,h3,h4 { font-family:var(--font-h) !important; color:var(--text) !important; letter-spacing:.03em; }
h3 { font-size:1.06rem !important; margin:.2rem 0 .6rem; color:var(--accent) !important; }
.brand { display:flex; align-items:center; gap:.9rem; flex-wrap:wrap; margin-bottom:.15rem; }
.brand h1 { font-size:1.6rem !important; margin:0; padding:0; }
.brand h1 span { color:var(--accent2); }
.eyebrow { font-family:var(--font-m); font-size:.78rem; color:var(--muted); letter-spacing:.12em; }
.tagline { color:var(--muted); margin:0 0 .4rem; }

/* cards */
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--surface); border:1px solid var(--line) !important;
  border-radius:var(--radius) !important; box-shadow:var(--shadow); }
[data-testid="stExpander"] { background:var(--surface); border:1px solid var(--line) !important; border-radius:var(--radius); box-shadow:var(--shadow); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color:var(--text) !important; }
/* the header's own background was Streamlit's cream in the open/hover/focus states, under our light text on dark themes */
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background:var(--surface) !important; }
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] details[open] > summary { background:var(--surface2) !important; }
.kpi { background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:var(--radius);
  padding:.75rem 1rem; min-height:92px; box-shadow:var(--shadow); }
.kpi.k-good { border-left-color:var(--good); } .kpi.k-warn { border-left-color:var(--warn); } .kpi.k-bad { border-left-color:var(--bad); }
.kpi.k-accent { border-left-color:var(--accent2); } .kpi.k-muted { border-left-color:var(--muted); } .kpi.k-info { border-left-color:var(--info); }
.kpi-label { font-family:var(--font-m); font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); }
.kpi-value { font-family:var(--font-h); font-weight:700; font-size:1.75rem; line-height:1.15; margin-top:.15rem; color:var(--text); }
.kpi-sub { font-size:.86rem; color:var(--muted); margin-top:.1rem; }

/* badges, pills */
.badge { display:inline-block; font-family:var(--font-m); font-size:.72rem; letter-spacing:.08em; padding:.16rem .62rem; border-radius:999px;
  border:1px solid currentColor; text-transform:uppercase; white-space:nowrap; font-weight:500; }
.pill { display:inline-flex; align-items:center; gap:.4rem; font-family:var(--font-m); font-size:.76rem; padding:.14rem .6rem; border-radius:999px;
  border:1px solid currentColor; margin:0 .3rem .3rem 0; }
.pill i { width:7px; height:7px; border-radius:50%; background:currentColor; }
.b-good,.p-good { color:var(--good); background:color-mix(in srgb, var(--good) 12%, transparent); }
.b-info,.p-info { color:var(--info); background:color-mix(in srgb, var(--info) 12%, transparent); }
.b-warn,.p-warn { color:var(--warn); background:color-mix(in srgb, var(--warn) 14%, transparent); }
.b-bad,.p-bad { color:var(--bad); background:color-mix(in srgb, var(--bad) 12%, transparent); }
.b-accent,.p-accent { color:var(--accent2); background:color-mix(in srgb, var(--accent2) 12%, transparent); }
.b-muted,.p-muted { color:var(--muted); background:color-mix(in srgb, var(--muted) 12%, transparent); }

/* meters */
.meter { position:relative; height:20px; background:var(--track); border-radius:6px; overflow:hidden; border:1px solid var(--line); }
.meter-fill { height:100%; }
.m-info{background:color-mix(in srgb,var(--info) 42%,var(--track))} .m-good{background:color-mix(in srgb,var(--good) 42%,var(--track))}
.m-warn{background:color-mix(in srgb,var(--warn) 42%,var(--track))} .m-bad{background:color-mix(in srgb,var(--bad) 42%,var(--track))}
.m-accent{background:color-mix(in srgb,var(--accent2) 42%,var(--track))} .m-muted{background:color-mix(in srgb,var(--muted) 38%,var(--track))}
.meter-text { position:absolute; inset:0; display:flex; align-items:center; justify-content:flex-end; padding-right:.6rem;
  font-family:var(--font-m); font-size:.75rem; color:var(--text); }

/* lists and rows */
.kvs .kv { display:flex; justify-content:space-between; gap:1rem; padding:.34rem 0; border-bottom:1px dashed var(--line); }
.kvs .kv:last-child { border-bottom:none; } .kv span { color:var(--muted); }
.kv b { font-family:var(--font-m); font-weight:500; text-align:right; color:var(--text); }
.feed-item { padding:.55rem 0; border-bottom:1px solid var(--line); } .feed-item:last-child { border-bottom:none; }
.feed-meta { font-family:var(--font-m); font-size:.74rem; color:var(--muted); margin-left:.5rem; }
.feed-item a { color:var(--text); text-decoration:none; border-bottom:1px dotted var(--muted); } .feed-item a:hover { color:var(--accent); }
.symbol { font-family:var(--font-h); font-size:1.05rem; color:var(--text); }
.reasons { margin:.5rem 0 0; padding-left:1.1rem; color:var(--muted); } .reasons li { margin:.15rem 0; color:var(--muted); }
.empty { border:1px dashed var(--muted); border-radius:var(--radius); padding:1.4rem; text-align:center; color:var(--muted); background:var(--surface); }
.empty b { color:var(--text); display:block; font-family:var(--font-h); margin-bottom:.3rem; letter-spacing:.04em; }
pre, code { white-space:pre-wrap !important; word-break:break-all; font-family:var(--font-m) !important; }
code { color:var(--accent) !important; background:color-mix(in srgb, var(--accent) 10%, transparent) !important; }

/* html tables (theme-aware; replaces canvas tables) */
.tbl-wrap { border:1px solid var(--line); border-radius:var(--radius); overflow:auto; background:var(--surface); }
.tbl { width:100%; border-collapse:collapse; font-size:.95rem; }
.tbl th { text-align:left; font-family:var(--font-m); font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:var(--muted);
  padding:.55rem .8rem; border-bottom:1px solid var(--line); background:var(--surface2); white-space:nowrap; }
.tbl td { padding:.5rem .8rem; border-bottom:1px solid var(--line); vertical-align:middle; color:var(--text); }
.tbl tr:last-child td { border-bottom:none; } .tbl td.num { text-align:right; font-family:var(--font-m); } .tbl .meter { min-width:110px; }

/* inputs and buttons */
[data-testid^="stBaseButton"] { font-family:var(--font-m) !important; font-size:.78rem !important; letter-spacing:.06em; text-transform:uppercase;
  background:var(--accent) !important; color:var(--on-accent) !important; border:1px solid var(--accent) !important; border-radius:8px !important; }
[data-testid^="stBaseButton"] * { color:var(--on-accent) !important; }
[data-testid^="stBaseButton"]:hover { filter:brightness(1.08); }
/* a disabled button (e.g. a control that changes shared state in the read-only public demo) must look unavailable */
[data-testid^="stBaseButton"]:disabled { background:var(--surface2) !important; border:1px dashed var(--line) !important;
  cursor:not-allowed !important; filter:none !important; }
[data-testid^="stBaseButton"]:disabled * { color:var(--muted) !important; }
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pills"] {
  background:var(--surface) !important; border:1px solid var(--line) !important; }
[data-testid="stBaseButton-segmented_control"] *, [data-testid="stBaseButton-pills"] * { color:var(--text) !important; }
[data-testid="stBaseButton-segmented_controlActive"] { border-color:var(--accent) !important; background:color-mix(in srgb, var(--accent) 14%, var(--surface)) !important; }
[data-testid="stBaseButton-segmented_controlActive"] * { color:var(--accent) !important; }
input, textarea, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background:var(--surface) !important; color:var(--text) !important; border-color:var(--line) !important; font-family:var(--font-m) !important; }
[data-baseweb="input"] button, [data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { color:var(--text) !important; background:var(--surface2) !important; }
[data-baseweb="select"] div, [data-baseweb="select"] input, [data-baseweb="select"] span,
[data-testid="stSelectbox"] div[role="combobox"], [data-testid="stSelectbox"] div[role="combobox"] * { background-color:var(--surface) !important; color:var(--text) !important; }
/* segmented controls / pills render plain <button>s inside these wrappers (no data-testid on the buttons themselves) */
[data-testid="stSegmentedControl"] button, [data-testid="stButtonGroup"] button { background:var(--surface) !important; color:var(--text) !important;
  border:1px solid var(--line) !important; text-transform:none; letter-spacing:.02em; }
[data-testid="stSegmentedControl"] button *, [data-testid="stButtonGroup"] button * { color:var(--text) !important; }
[data-testid="stSegmentedControl"] button[aria-checked="true"], [data-testid="stSegmentedControl"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[aria-pressed="true"] {
  background:color-mix(in srgb, var(--accent) 16%, var(--surface)) !important; border-color:var(--accent) !important; }
[data-testid="stSegmentedControl"] button[aria-checked="true"] *, [data-testid="stSegmentedControl"] button[aria-pressed="true"] * { color:var(--accent) !important; }
[data-baseweb="select"] svg { fill:var(--muted) !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"] li, [role="option"] { background:var(--surface) !important; color:var(--text) !important; }
[data-baseweb="popover"] li:hover, [role="option"]:hover { background:var(--surface2) !important; }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] { background:var(--surface) !important; color:var(--text) !important; }
[data-testid="stFileUploaderDropzone"] { background:var(--surface); border:1px dashed var(--muted); }
[data-testid="stFileUploaderDropzone"] * { color:var(--muted) !important; }
[data-testid="stAlert"] { background:var(--surface) !important; border:1px solid var(--line); border-radius:var(--radius); }
[data-testid="stAlert"] * { color:var(--text) !important; }
[data-testid="stToast"] { background:var(--surface); color:var(--text); }
/* chat: a themed input (Streamlit's default is a bright box that clashes with every theme) and message bubbles */
[data-testid="stChatInput"] { background:var(--surface) !important; border:1px solid var(--muted) !important; border-radius:var(--radius) !important; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb] { background:transparent !important; border-color:transparent !important; }
[data-testid="stChatInput"] textarea { color:var(--text) !important; background:transparent !important; caret-color:var(--accent2); -webkit-text-fill-color:var(--text); }
[data-testid="stChatInput"] textarea::placeholder { color:var(--muted) !important; opacity:1 !important; -webkit-text-fill-color:var(--muted); }
[data-testid="stChatInput"] button { background:var(--accent) !important; color:var(--on-accent) !important; }
[data-testid="stChatInput"] button svg { fill:var(--on-accent) !important; }
[data-testid="stChatMessage"] { background:var(--surface) !important; border:1px solid var(--line); border-radius:var(--radius); padding:.8rem 1rem; }
[data-testid="stChatMessage"] * { color:var(--text); }
/* tooltips, popovers and dropdown menus render in a body-level portal with Streamlit's own (cream) colours: theme them */
[data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] [role="tooltip"], [data-testid="stTooltipContent"], [data-baseweb="popover"] > div {
  background:var(--surface2) !important; color:var(--text) !important; border:1px solid var(--muted); border-radius:6px; }
[data-baseweb="tooltip"] *, [data-testid="stTooltipContent"] *, [data-baseweb="popover"] li, [data-baseweb="popover"] li * { color:var(--text) !important; }
[data-baseweb="popover"] ul { background:var(--surface2) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] [aria-selected="true"] { background:color-mix(in srgb, var(--accent) 22%, var(--surface2)) !important; }
/* placeholders must stay readable (they were inheriting a near-background colour) */
input::placeholder, textarea::placeholder { color:var(--muted) !important; opacity:1 !important; -webkit-text-fill-color:var(--muted); }
[data-baseweb="select"] [class*="placeholder"], [data-baseweb="select"] input::placeholder { color:var(--muted) !important; opacity:1 !important; }
/* the file-upload button is a filled accent button: its label must be the on-accent colour, not the dropzone's muted grey */
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { color:var(--on-accent) !important; background-color:var(--accent); }
/* raw JSON viewer: dark themes otherwise get a light box */
[data-testid="stJson"], [data-testid="stJson"] > div { background:var(--surface) !important; }
[data-testid="stJson"] * { color:var(--text) !important; background:transparent !important; }
[data-testid="stSpinner"] * { color:var(--muted) !important; }
hr { border-color:var(--line) !important; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:.25rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:.65rem 1.1rem; background:transparent; border-radius:8px 8px 0 0; }
.stTabs [data-baseweb="tab"] p { font-family:var(--font-h) !important; font-size:.95rem !important; letter-spacing:.06em; color:var(--muted) !important; }
.stTabs [aria-selected="true"] { background:color-mix(in srgb, var(--accent) 8%, transparent) !important; box-shadow:inset 0 -3px 0 var(--accent2); }
.stTabs [aria-selected="true"] p { color:var(--text) !important; font-weight:700; }
.stTabs [data-baseweb="tab-highlight"] { display:none; }

/* fluid layout: the page, cards and charts flex to fill the window instead of sitting at fixed sizes */
.block-container { padding-top:1.6rem; max-width:min(1760px, 97vw); padding-left:clamp(1rem, 2.6vw, 3.2rem); padding-right:clamp(1rem, 2.6vw, 3.2rem); }
[data-testid="stHorizontalBlock"] { align-items:stretch; gap:1rem !important; flex-wrap:wrap; }
/* elastic reflow at ANY width, card by card: a column holding a card (or KPI tile) won't shrink below a readable width,
   so when the row runs out of room the last card drops to a new line and the cards on each line share it.
   Columns that only hold controls (a button, a small input) keep their natural size and never force a wrap. */
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:min-content !important; }
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has(.kpi, [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stPlotlyChart"]) {
  min-width:min(100%, clamp(220px, 19vw, 300px)) !important; }
/* a row of KPI tiles (container key "kpis-...") is an auto-fit grid: tiles keep one size, and a lone tile on the last line doesn't stretch */
[class*="st-key-kpis-"] [data-testid="stHorizontalBlock"] { display:grid; grid-template-columns:repeat(auto-fit, minmax(clamp(170px, 15vw, 250px), 1fr)); }
[class*="st-key-kpis-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:0 !important; width:auto !important; flex:none !important; }
/* small "heading + button" rows and form rows stay on one line, and buttons never break into letters */
[class*="st-key-hdr-"] [data-testid="stHorizontalBlock"], [data-testid="stForm"] [data-testid="stHorizontalBlock"] { flex-wrap:nowrap; align-items:center; }
/* in a "text + button" row the button takes only the room it needs and the text gets the rest */
[class*="st-key-hdr-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child { flex:0 0 auto !important; width:auto !important; }
[class*="st-key-hdr-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child { flex:1 1 0 !important; min-width:0 !important; width:auto !important; }
/* alert rows: text wants at least ~220px; if the panel is narrower than text + button, the button drops below instead of squeezing the text */
[class*="st-key-hdr-alert-"] [data-testid="stHorizontalBlock"] { flex-wrap:wrap; align-items:flex-start; }
[class*="st-key-hdr-alert-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child { flex:1 1 220px !important; min-width:min(100%, 220px) !important; }
[data-testid^="stBaseButton"] { white-space:nowrap; }
[data-testid="stColumn"] { display:flex; flex-direction:column; }
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] { flex:1 1 auto; }
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"]:only-child,
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:only-child { flex:1 1 auto; }
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"]:only-child > div { height:100%; }
.kpi { height:100%; }
/* trajectory charts scale with the window: the wrapper owns a viewport-based height and the chart fills it */
[class*="st-key-traj-"] { height:clamp(320px, 50vh, 720px) !important; min-height:0; flex:0 0 auto !important; }
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-traj-"]) { height:auto !important; }   /* let the parent grow to the chart instead of clipping it */
[class*="st-key-traj-"] [data-testid="stElementContainer"], [class*="st-key-traj-"] [data-testid="stPlotlyChart"],
[class*="st-key-traj-"] [data-testid="stPlotlyChart"] > div, [class*="st-key-traj-"] .js-plotly-plot, [class*="st-key-traj-"] .plot-container,
[class*="st-key-traj-"] .svg-container { height:100% !important; width:100% !important; }
@media (max-width: 900px) { [class*="st-key-traj-"] { height:clamp(280px, 42vh, 420px) !important; } }

/* sidebar */
section[data-testid="stSidebar"] { background:var(--surface2); border-right:1px solid var(--line); }
section[data-testid="stSidebar"] .brand h1 { font-size:1.15rem !important; }
[data-testid="stSidebarCollapseButton"] * , [data-testid="stExpandSidebarButton"] * { color:var(--muted) !important; }

/* demo mode: a persistent, unmistakable "synthetic data" notice (theme tokens only, so it reads in every theme) */
.demo-banner { display:flex; align-items:center; gap:.4rem .9rem; flex-wrap:wrap; margin:.35rem 0 .9rem; padding:.6rem .95rem;
  border:1px solid var(--warn); border-left:5px solid var(--warn); border-radius:var(--radius);
  background:color-mix(in srgb, var(--warn) 9%, var(--surface)); box-shadow:var(--shadow); }
.demo-banner .badge { color:var(--warn); background:color-mix(in srgb, var(--warn) 14%, transparent); font-weight:700; }
.demo-banner span.demo-text { flex:1 1 18rem; color:var(--text); font-size:.93rem; line-height:1.45; }
.demo-banner span.demo-text b { color:var(--text); }
.demo-tag { display:inline-block; margin:.1rem 0 .4rem; }
"""


DEMO_NOTICE = ("Everything here is fictional and generated offline: companies, tickers, prices, filings, headlines "
               "and the portfolio. No market data, no brokerage account, no live services. Not investment advice.")


def demo_banner() -> str:
    """The demo-mode notice shown at the top of every page."""
    return (f'<div class="demo-banner" role="note" aria-label="Demonstration with synthetic data">'
            f'<span class="badge">Demo · synthetic data</span><span class="demo-text"><b>Portfolio demo.</b> '
            f'{esc(DEMO_NOTICE)}</span></div>')


def css(key: Optional[str] = None) -> str:
    """The full <style> block for a theme.  Every colour comes from its tokens, so a theme is just a palette."""
    t = get_theme(key)
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.tokens.items()) + "}"
    return f"<style>@import url('{t.fonts_url}');{root}{BASE_CSS}{t.extra_css}</style>"


def brand(theme: Optional[Theme] = None, sidebar: bool = False) -> str:
    """Brand header markup for the active theme."""
    t = theme or get_theme(None)
    mark = f'<span class="seal">{esc(t.brand_mark)}</span>' if t.brand_mark else ""
    if sidebar:
        return f'<div class="brand">{mark}<h1>STOCKHELP<span>//101</span></h1></div>'
    return f'<div class="brand">{mark}<h1>MARKET <span>RADAR</span></h1><span class="eyebrow">{esc(t.eyebrow)}</span></div>'


# ----------------------------------------------------------------------------- tables
def table(columns: List[tuple], rows: List[Dict[str, Any]]) -> str:
    """Theme-aware HTML table.  columns = [(key, label, kind)], kind in text|num|pct|money|bar|badge|cap.
    Values are escaped; missing values show an em dash."""
    def cell(kind: str, v: Any) -> str:
        if v in (None, ""):
            return '<td class="num">—</td>' if kind in ("num", "pct", "money", "cap") else "<td>—</td>"
        if kind == "pct":
            return f'<td class="num">{esc(f"{float(v):.1f}%")}</td>'
        if kind == "money":
            return f'<td class="num">{esc(money(v))}</td>'
        if kind == "cap":
            return f'<td class="num">{esc(big_money(v))}</td>'
        if kind == "num":
            return f'<td class="num">{esc(f"{float(v):,.1f}")}</td>'
        if kind == "bar":
            return f"<td>{bar(float(v), 'accent', f'{float(v):.0f}')}</td>"
        if kind == "badge":
            return f"<td>{badge(v)}</td>"
        return f"<td>{esc(v)}</td>"

    head = "".join(f"<th>{esc(label)}</th>" for _, label, _ in columns)
    body = "".join("<tr>" + "".join(cell(kind, r.get(key)) for key, _, kind in columns) + "</tr>" for r in rows)
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
