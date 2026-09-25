"""UI helpers escape everything: headlines, names and reasons come from external sources."""

import pytest

from src import ui_theme as ui

XSS = '<img src=x onerror=alert(1)>'


@pytest.mark.parametrize("render", [
    lambda: ui.badge(XSS), lambda: ui.pill(XSS), lambda: ui.kpi(XSS, XSS, XSS), lambda: ui.rows([(XSS, XSS)]),
    lambda: ui.bar(50, "info", XSS), lambda: ui.reasons([XSS]), lambda: ui.link(XSS, "https://example.com/?a=1&b=2"),
])
def test_helpers_escape_markup(render):
    out = render()
    assert "<img" not in out and "&lt;img" in out


def test_unsafe_link_schemes_are_dropped():
    for bad in ("javascript:alert(1)", "data:text/html,x", "  JavaScript:alert(1)", "//evil.com", None, ""):
        assert ui.safe_url(bad) is None
        assert "href" not in ui.link("title", bad)
    assert 'href="https://ok.example/x"' in ui.link("t", "https://ok.example/x")


def test_link_attribute_cannot_be_broken_out_of():
    out = ui.link("t", 'https://ok.example/"onmouseover="alert(1)')
    assert '"onmouseover' not in out


def test_bar_clamps_and_handles_missing():
    assert "width:100.0%" in ui.bar(250)
    assert "width:0.0%" in ui.bar(-5)
    assert "n/a" in ui.bar(None)


def test_verdicts_map_to_consistent_kinds():
    assert ui.kind_for("add") == "good" and ui.kind_for("REVIEW") == "warn" and ui.kind_for("SELL") == "bad"
    assert ui.kind_for("something new") == "muted"
    assert "b-muted" in ui.badge("mystery") and "b-good" in ui.badge("x", "good")


def test_formatters_tolerate_missing_and_bad_values():
    assert ui.money(None) == "—" and ui.money("abc") == "—" and ui.money("1234.5") == "$1,234.50"
    assert ui.big_money(5.4e12) == "$5.4T" and ui.big_money(2.5e9) == "$2.5B" and ui.big_money(None) == "—"
    assert ui.pct(0.0123, 1, signed=True, scale=100) == "+1.2%" and ui.pct(None) == "—"
    assert "—" in ui.rows([("k", None)])


def test_dollar_signs_are_protected_from_latex_rendering():
    assert ui.html_dollars("<b>$4.02 and $10</b>") == "<b>&#36;4.02 and &#36;10</b>"
    assert ui.md_dollars("$4.02 and $10") == "\\$4.02 and \\$10"
    assert "$" not in ui.html_dollars(ui.kpi("Cash", ui.money(1234.5)))


# ---------------------------------------------------------------- themes: readability and comfort
REQUIRED_TOKENS = {"bg", "bg2", "surface", "surface2", "line", "track", "text", "muted", "accent", "on-accent", "accent2",
                   "good", "warn", "bad", "info", "radius", "shadow", "font-h", "font-b", "font-m", "pattern"}
THEME_KEYS = list(ui.THEMES)


def mix(base: str, over: str, amount: float) -> str:
    b, o = base.lstrip("#"), over.lstrip("#")
    ch = [round(int(b[i:i + 2], 16) * (1 - amount) + int(o[i:i + 2], 16) * amount) for i in (0, 2, 4)]
    return "#" + "".join(f"{c:02x}" for c in ch)


@pytest.mark.parametrize("key", THEME_KEYS)
def test_theme_defines_every_token_and_chart_colour(key):
    t = ui.THEMES[key]
    assert REQUIRED_TOKENS <= set(t.tokens)
    assert {"up", "down", "ma50", "ma200", "rsi", "grid", "text", "template"} <= set(t.chart)
    assert t.dark == (t.chart["template"] == "plotly_dark")


@pytest.mark.parametrize("key", THEME_KEYS)
def test_text_is_readable_but_not_harsh(key):
    tk = ui.THEMES[key].tokens
    for background in ("bg", "surface", "surface2"):
        assert ui.contrast_ratio(tk["text"], tk[background]) >= 7.0, f"{key}: body text on {background}"
        assert ui.contrast_ratio(tk["muted"], tk[background]) >= 4.5, f"{key}: muted text on {background}"
    assert ui.contrast_ratio(tk["text"], tk["bg"]) <= 16.0, f"{key}: harsher than needed (eye strain)"
    assert tk["bg"].lower() not in ("#ffffff", "#000000") and tk["text"].lower() not in ("#ffffff", "#000000")


@pytest.mark.parametrize("key", THEME_KEYS)
def test_status_colours_are_legible_as_badge_text_and_on_buttons(key):
    tk = ui.THEMES[key].tokens
    for name in ("good", "warn", "bad", "info", "accent2"):
        tinted = mix(tk["surface"], tk[name], 0.14)                   # a badge is its colour over a 14% tint of itself
        assert ui.contrast_ratio(tk[name], tinted) >= 4.5, f"{key}: {name} badge text"
        assert ui.contrast_ratio(tk[name], tk["surface"]) >= 4.5, f"{key}: {name} on a card"
    assert ui.contrast_ratio(tk["on-accent"], tk["accent"]) >= 4.5, f"{key}: button text"
    assert ui.contrast_ratio(tk["accent"], tk["surface"]) >= 4.5, f"{key}: accent headings on a card"


@pytest.mark.parametrize("key", THEME_KEYS)
def test_chart_lines_are_visible_against_the_card(key):
    t = ui.THEMES[key]
    for line in ("up", "down", "ma50", "ma200", "rsi"):
        assert ui.contrast_ratio(t.chart[line], t.tokens["surface"]) >= 3.0, f"{key}: chart {line}"
    assert ui.contrast_ratio(t.chart["up"], t.chart["down"]) >= 1.0 and t.chart["up"] != t.chart["down"]


def test_only_the_night_theme_is_dark_and_the_default_is_light():
    assert [k for k, t in ui.THEMES.items() if t.dark] == ["sumi"]
    assert not ui.get_theme(ui.DEFAULT_THEME).dark and ui.DEFAULT_THEME == "washi"


@pytest.mark.parametrize("key", THEME_KEYS)
def test_stylesheet_is_built_from_tokens_with_no_leftover_neon(key):
    out = ui.css(key)
    assert out.startswith("<style>") and out.endswith("</style>") and "--accent:" in out and "var(--surface)" in out
    for neon in ("#00f0ff", "#ff2bd6", "#7a2bff", "#05050a", "#0d0d1a", "#19f5a0"):
        assert neon not in out.lower()


def test_theme_resolution_prefers_url_then_saved_then_default():
    assert ui.resolve_theme("sumi", "arcade") == "sumi"
    assert ui.resolve_theme(None, "arcade") == "arcade"
    assert ui.resolve_theme("nonsense", "arcade") == "arcade"
    assert ui.resolve_theme("nonsense", "also-bad") == ui.DEFAULT_THEME and ui.resolve_theme(None) == ui.DEFAULT_THEME
    assert ui.get_theme("nope").key == ui.DEFAULT_THEME


def test_contrast_maths_matches_wcag_reference_values():
    assert ui.contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0, abs=0.01)
    assert ui.contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.05)
    assert ui.contrast_ratio("#123456", "#123456") == 1.0


# ---------------------------------------------------------------- html table and brand
def test_table_escapes_values_and_formats_by_kind():
    out = ui.table([("s", "Symbol", "text"), ("p", "Off high", "pct"), ("c", "Cap", "cap"), ("b", "Setup", "bar"),
                    ("v", "Verdict", "badge"), ("m", "Price", "money")],
                   [{"s": '<script>x</script>', "p": -23.456, "c": 2.5e9, "b": 61, "v": "SETUP", "m": 12.5},
                    {"s": "OK", "p": None, "c": None, "b": None, "v": None, "m": None}])
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "-23.5%" in out and "$2.5B" in out and "$12.50" in out and "b-good" in out and "width:61.0%" in out
    assert out.count("—") >= 5                                           # missing values are dashes, not zeros


def test_brand_marks_and_eyebrows_are_theme_specific_and_escaped():
    assert "株" in ui.brand(ui.THEMES["washi"]) and "▶" in ui.brand(ui.THEMES["arcade"])
    assert 'class="seal"' not in ui.brand(ui.THEMES["daylight"])
    assert "STOCKHELP" in ui.brand(ui.THEMES["washi"], sidebar=True) and "eyebrow" not in ui.brand(ui.THEMES["washi"], sidebar=True)
