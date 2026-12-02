"""
NewsSentimentCollector

Fetches news headlines and computes a sentiment score.  Works keyless via
Google News RSS by default, or via NewsAPI / GNews when an API key is present.

Set NEWS_API_KEY + NEWS_PROVIDER (newsapi | gnews | rss) in .env.
"""

from __future__ import annotations

import math
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional
import requests


def parse_time(value: Any) -> Optional[datetime]:
    """RFC 822 (RSS) or ISO 8601 (NewsAPI/GNews) timestamp -> aware UTC datetime, or None."""
    if not value:
        return None
    try:
        t = parsedate_to_datetime(str(value))
    except (TypeError, ValueError):
        try:
            t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


_LEGAL_WORDS = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc", "lp",
                "holdings", "holding", "group", "the", "sa", "ag", "nv", "class", "cl"}


def news_query(symbol: str, company_name: Optional[str] = None) -> str:
    """News search query for a stock.

    A bare ticker is unreliable: "YOU stock" matches "Should You Buy ... Stock?" headlines about other
    companies, and F, A, IT, ON, ALL, NOW have the same problem.  With a company name, search for the quoted
    name AND the ticker instead; without one, fall back to the quoted ticker.
    """
    symbol = symbol.upper()
    words = re.findall(r"[A-Za-z0-9&'\-]+", (company_name or "").replace(",", " "))
    words = [w for w in words if w.lower() not in _LEGAL_WORDS]
    if not words:
        return f'"{symbol}" stock'
    return f'"{" ".join(words[:3])}" {symbol} stock'


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def coverage_stats(headlines: List[Dict[str, Any]], now: Optional[datetime] = None,
                   min_items: int = 10, min_tone_items: int = 5) -> Optional[Dict[str, Any]]:
    """
    How much news there is *now* compared with a normal day, measured from publication dates.

      articles_24h      headlines published in the last 24 hours
      baseline_per_day  average per day over the full days before that (the oldest, partial day is excluded)
      coverage_ratio    articles_24h / max(baseline, 1)
      recent_tone       average tone of the last 48 hours; older_tone: everything before

    Returns None when the dates cannot support a comparison (too few dated items, or a very busy stock whose
    feed only reaches back a day or two), so the caller can say "unknown" rather than invent a trend.
    """
    now = now or datetime.now(timezone.utc)
    dated = []
    for h in headlines:
        t = parse_time(h.get("published_at"))
        if t is not None:
            dated.append(((now - t).total_seconds() / 86400.0, h.get("sentiment", 0.0)))
    dated = [(age, tone) for age, tone in dated if age >= -0.05]          # ignore items dated in the future
    if len(dated) < min_items:
        return None
    span_days = int(max(age for age, _ in dated))                           # complete days the feed reaches back
    baseline_days = span_days - 1                                           # exclude the oldest, partial day
    if baseline_days < 2:
        return None
    counts = [sum(1 for age, _ in dated if d <= age < d + 1) for d in range(1, baseline_days + 1)]
    baseline = sum(counts) / len(counts)
    last24 = sum(1 for age, _ in dated if age < 1)
    recent = [tone for age, tone in dated if age < 2]
    older = [tone for age, tone in dated if age >= 2]
    return {
        "articles_24h": last24, "baseline_per_day": round(baseline, 2),
        "coverage_ratio": round(last24 / max(baseline, 1.0), 2),
        "recent_tone": _mean(recent) if len(recent) >= min_tone_items else None,
        "older_tone": _mean(older) if len(older) >= min_tone_items else None,
        "baseline_days": baseline_days,
    }


def buzz_score(stats: Dict[str, Any], min_articles: int = 5, min_baseline: float = 3.0) -> float:
    """0-100, 50 = a normal day.  A coverage surge and/or a turn towards positive tone raise it.
    A surge only counts if there are at least `min_articles` headlines (1 vs 0.3 a day is noise)."""
    score = 50.0
    if stats["articles_24h"] >= min_articles:
        score += 12.0 * math.log2(max(stats["coverage_ratio"], 0.25))       # 2x = +12, 4x = +24, 8x = +36
    elif stats["coverage_ratio"] < 1 and stats["baseline_per_day"] >= min_baseline:
        # Quieter than usual only means something for a stock that normally has real coverage:
        # zero headlines today is completely normal for one that averages under a few a day.
        score += 12.0 * math.log2(max(stats["coverage_ratio"], 0.25))
    if stats.get("recent_tone") is not None and stats.get("older_tone") is not None:
        score += 100.0 * (stats["recent_tone"] - stats["older_tone"])
    return max(0.0, min(100.0, score))


# One feed fetch per query per few minutes, shared across requests: the API's /analyze and /news (and the monitor) ask for
# the same headlines within seconds of each other, and each Google News round trip costs several seconds.
_HEADLINE_TTL = 600
_headline_cache: Dict[str, Any] = {}


class NewsSentimentCollector:
    def __init__(self, api_key: Optional[str] = None, provider: Optional[str] = None):
        self.api_key = api_key or os.getenv("NEWS_API_KEY")
        self.provider = (provider or os.getenv("NEWS_PROVIDER", "rss")).lower()
        from src.demo_data import is_demo_mode
        if is_demo_mode():
            self.provider = "demo (synthetic)"      # reported as the headline source: never "rss" in the demo
        self.session = requests.Session()

    def fetch_headlines(self, query: str, page_size: int = 20) -> List[Dict[str, Any]]:
        from src.demo_data import is_demo_mode, news_headlines
        if is_demo_mode():
            return news_headlines(query)
        key = f"{self.provider}|{query}"
        hit = _headline_cache.get(key)
        if hit and time.time() - hit[0] < _HEADLINE_TTL and len(hit[1]) >= 1:
            return hit[1]
        if self.provider == "newsapi" and self.api_key:
            items = self._fetch_newsapi(query, page_size)
        elif self.provider == "gnews" and self.api_key:
            items = self._fetch_gnews(query, page_size)
        else:
            items = self._fetch_rss(query)
        if items:                                   # failures raise and empty results are not cached, so a retry can succeed
            _headline_cache[key] = (time.time(), items)
        return items

    # -- providers -----------------------------------------------------------
    def _fetch_newsapi(self, query: str, page_size: int) -> List[Dict[str, Any]]:
        url = "https://newsapi.org/v2/everything"
        params = {"q": query, "apiKey": self.api_key, "pageSize": page_size, "sortBy": "publishedAt"}
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return [
            {"title": a.get("title"), "link": a.get("url"), "published_at": a.get("publishedAt"), "source": (a.get("source") or {}).get("name")}
            for a in resp.json().get("articles", [])
        ]

    def _fetch_gnews(self, query: str, page_size: int) -> List[Dict[str, Any]]:
        url = "https://gnews.io/api/v4/search"
        params = {"q": query, "apikey": self.api_key, "max": page_size}
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return [
            {"title": a.get("title"), "link": a.get("url"), "published_at": a.get("publishedAt"), "source": (a.get("source") or {}).get("name")}
            for a in resp.json().get("articles", [])
        ]

    def _fetch_rss(self, query: str) -> List[Dict[str, Any]]:
        url = "https://news.google.com/rss/search"
        params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        items: List[Dict[str, Any]] = []
        for item in root.iter("item"):
            title_el = item.find("title")
            link_el = item.find("link")
            date_el = item.find("pubDate")
            source_el = item.find("source")
            items.append({
                "title": title_el.text if title_el is not None else "",
                "link": link_el.text if link_el is not None else None,
                "published_at": date_el.text if date_el is not None else None,
                "source": source_el.text if source_el is not None else None,
            })
        return items

    # -- sentiment -----------------------------------------------------------
    def get_sentiment_summary(self, query: str) -> Dict[str, Any]:
        try:
            from textblob import TextBlob  # type: ignore
        except ImportError:
            TextBlob = None  # type: ignore

        try:
            headlines = self.fetch_headlines(query)
        except Exception as e:  # pragma: no cover - network dependent
            return {
                "headline_count": 0,
                "average_sentiment": 0.0,
                "source": self.provider,
                "status": "unavailable",
                "error": str(e),
            }

        scores = []
        for article in headlines:
            text = article.get("title") or ""
            if text and TextBlob is not None:
                scores.append(TextBlob(text).sentiment.polarity)  # type: ignore[attr-defined]  # stub types .sentiment as cached_property

        return {
            "headline_count": len(headlines),
            "average_sentiment": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "source": self.provider,
            "status": "ok" if headlines else "empty",
        }

    # -- headlines + trend -----------------------------------------------------
    def get_news_and_trend(self, query: str, page_size: int = 30) -> Dict[str, Any]:
        """
        Return scored headlines plus a "buzz" trend measured from publication dates: how many
        headlines appeared in the last 24 hours versus a normal day, and whether the tone of the
        last two days differs from before.  A high buzz_score means coverage is surging and/or
        turning more positive.  If the dates can't support that comparison, method is
        "tone_only" and coverage volume is reported as unknown (None), not as unchanged.
        """
        try:
            from textblob import TextBlob  # type: ignore
        except ImportError:
            TextBlob = None  # type: ignore

        try:
            headlines = self.fetch_headlines(query, page_size)
        except Exception as e:  # pragma: no cover - network dependent
            return {"status": "unavailable", "error": str(e), "source": self.provider, "headlines": []}

        scored = []
        for article in headlines:
            text = article.get("title") or ""
            polarity = TextBlob(text).sentiment.polarity if (text and TextBlob is not None) else 0.0  # type: ignore[attr-defined]
            scored.append({**article, "sentiment": round(polarity, 4)})

        def avg(items):
            vals = [a["sentiment"] for a in items]
            return sum(vals) / len(vals) if vals else 0.0

        stats = coverage_stats(scored)
        if stats is not None:
            method = "publication_dates"
            recent_sent = stats["recent_tone"] if stats["recent_tone"] is not None else avg(scored)
            older_sent = stats["older_tone"] if stats["older_tone"] is not None else avg(scored)
            buzz = buzz_score(stats)
            volume_shift = round(stats["articles_24h"] - stats["baseline_per_day"], 1)
        else:
            # Not enough dated items to measure coverage. Say so, and fall back to tone only
            # (newer half vs older half); coverage volume is unknown, not "unchanged".
            method = "tone_only"
            half = max(1, len(scored) // 2)
            recent_sent, older_sent = avg(scored[:half]), avg(scored[half:])
            buzz = max(0.0, min(100.0, 50.0 + 100.0 * (recent_sent - older_sent)))
            volume_shift = None

        return {
            "status": "ok" if headlines else "empty",
            "source": self.provider,
            "method": method,
            "headline_count": len(scored),
            "average_sentiment": round(avg(scored), 4),
            "recent_sentiment": round(recent_sent, 4),
            "older_sentiment": round(older_sent, 4),
            "sentiment_shift": round(recent_sent - older_sent, 4),
            "articles_24h": stats["articles_24h"] if stats else None,
            "baseline_per_day": stats["baseline_per_day"] if stats else None,
            "coverage_ratio": stats["coverage_ratio"] if stats else None,
            "volume_shift": volume_shift,
            "buzz_score": round(buzz, 1),
            "trend": "HEATING UP" if buzz >= 65 else ("COOLING OFF" if buzz <= 35 else "STEADY"),
            "headlines": scored,
        }