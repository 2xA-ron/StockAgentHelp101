"""
InnovationCollector: how much a company invests in innovation, from open, keyless sources.

  * SEC EDGAR XBRL (official): R&D expense, R&D as a share of revenue, and R&D growth.
  * OpenAlex (open scholarly data): the company's research-paper output and its trend,
    used only when the company name matches an OpenAlex company institution exactly.

Statuses (never a fake zero):
  ok              at least one measurable innovation signal
  not_applicable  the company does not report R&D expense (banks, retailers, ...)
  unavailable     a source failed, so nothing can be said

No API keys or accounts.  The SEC requires a descriptive User-Agent (SEC_USER_AGENT).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from concurrent.futures import ThreadPoolExecutor

RD_CONCEPTS = ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]
REVENUE_CONCEPTS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json"
OPENALEX = "https://api.openalex.org"

from src.demo_data import cache_root

_CACHE_DIR = cache_root()
_TICKERS_TTL = 7 * 24 * 3600
_RESULT_TTL = 6 * 3600
_result_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
# Filings change quarterly, so a good result is kept on disk for a week: it survives restarts and is shared by the API,
# the monitor and the dashboard.  (Looking it up takes ~25 s; failures are never stored, so they get retried.)
_DISK_CACHE = _CACHE_DIR / "innovation_cache.json"
_DISK_TTL = 7 * 24 * 3600


def _disk_read() -> Dict[str, Any]:
    try:
        return json.loads(_DISK_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _disk_write(symbol: str, result: Dict[str, Any]) -> None:
    try:
        data = {k: v for k, v in _disk_read().items() if time.time() - v.get("t", 0) < _DISK_TTL}
        data[symbol] = {"t": time.time(), "result": result}
        _DISK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _DISK_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(_DISK_CACHE)
    except (OSError, TypeError, ValueError):
        pass                                              # a cache write must never break an analysis

_LEGAL = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc",
          "sa", "ag", "nv", "holdings", "group", "the", "lp"}


class NotFound(Exception):
    """The source answered that it has no such record (HTTP 404)."""


# ----------------------------------------------------------------------------- pure parsing
def annual_series(concept_json: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Fiscal-year values (end date, USD) from a 10-K, one per period end, newest filing wins."""
    best: Dict[str, Tuple[str, float]] = {}
    for f in (concept_json.get("units") or {}).get("USD", []):
        if f.get("form") not in ("10-K", "10-K/A") or not f.get("start") or not f.get("end"):
            continue
        days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
        if not 350 <= days <= 380:            # full-year periods only; skips quarters and 9-month YTD facts
            continue
        filed = f.get("filed") or ""
        if f["end"] not in best or filed >= best[f["end"]][0]:
            best[f["end"]] = (filed, float(f["val"]))
    return sorted((end, val) for end, (_, val) in best.items())


def rd_metrics(rd: List[Tuple[str, float]], revenue: List[Tuple[str, float]]) -> Optional[Dict[str, Any]]:
    """R&D level, growth and intensity from annual series; None if there is no usable R&D."""
    if not rd:
        return None
    end, latest = rd[-1]
    out: Dict[str, Any] = {"fiscal_year_end": end, "rd_expense": latest, "rd_growth_pct": None,
                           "rd_intensity_pct": None, "rd_cagr_3y_pct": None}
    if len(rd) >= 2 and rd[-2][1] > 0:
        out["rd_growth_pct"] = round((latest / rd[-2][1] - 1) * 100, 1)
    if len(rd) >= 4 and rd[-4][1] > 0:
        out["rd_cagr_3y_pct"] = round(((latest / rd[-4][1]) ** (1 / 3) - 1) * 100, 1)
    rev = dict(revenue).get(end)
    if rev and rev > 0:
        out["rd_intensity_pct"] = round(latest / rev * 100, 2)
    return out


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def innovation_score(rd: Optional[Dict[str, Any]], research: Optional[Dict[str, Any]]) -> Optional[float]:
    """0-1 innovation score, anchored on reported R&D.  Research output only supplements it: a company that
    reports no R&D (a bank with a research group, say) gets no score rather than one built from papers alone."""
    if not rd or (rd.get("rd_intensity_pct") is None and rd.get("rd_growth_pct") is None):
        return None
    parts: List[Tuple[float, float]] = []
    if rd and rd.get("rd_intensity_pct") is not None:
        parts.append((0.55, _clip(rd["rd_intensity_pct"] / 20.0)))                 # 20% of revenue = full marks
    if rd and rd.get("rd_growth_pct") is not None:
        parts.append((0.30, _clip((rd["rd_growth_pct"] + 5.0) / 35.0)))            # -5% -> 0, +30% -> 1
    if research and research.get("trend_pct") is not None and (research.get("papers_last_year") or 0) >= 50:
        parts.append((0.15, _clip((research["trend_pct"] + 10.0) / 40.0)))
    weight = sum(w for w, _ in parts)
    return round(sum(w * v for w, v in parts) / weight, 4) if weight else None


def normalize_name(name: str) -> str:
    name = re.sub(r"\([^)]*\)", " ", (name or "").lower())       # "Nvidia (United States)" -> "nvidia"
    tokens = [t for t in re.findall(r"[a-z0-9]+", name) if t not in _LEGAL]
    return " ".join(tokens)


def matching_institutions(company_name: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OpenAlex company institutions whose name equals the company's (after removing legal suffixes/countries).
    Deliberately strict: a wrong match would attribute another organisation's research to this stock."""
    target = normalize_name(company_name)
    if not target:
        return []
    return [r for r in results if r.get("type") == "company" and normalize_name(r.get("display_name")) == target]


def research_trend(counts_by_year: Dict[int, int], current_year: int) -> Optional[Dict[str, Any]]:
    """Papers in the last complete year, and last-2-years vs the 2 years before (complete years only)."""
    last = current_year - 1
    recent = [counts_by_year.get(last - i, 0) for i in range(2)]
    prior = [counts_by_year.get(last - 2 - i, 0) for i in range(2)]
    if sum(prior) <= 0:
        return None
    return {"papers_last_year": counts_by_year.get(last, 0),
            "trend_pct": round((sum(recent) / sum(prior) - 1) * 100, 1)}


# ----------------------------------------------------------------------------- collector
class InnovationCollector:
    def __init__(self, http_get: Optional[Callable[..., Any]] = None):
        self.user_agent = os.getenv("SEC_USER_AGENT", "StockHelpAgent101 contact@example.com")
        self._http_get = http_get or self._default_get

    def _default_get(self, url: str, params: Optional[Dict] = None) -> Any:
        # The SEC needs a descriptive User-Agent; nothing identifying is sent to OpenAlex.
        headers = {"User-Agent": self.user_agent} if "sec.gov" in url else {"User-Agent": "StockHelpAgent101"}
        resp = requests.get(url, params=params, headers=headers, timeout=20)
        if resp.status_code == 404:
            raise NotFound(url)
        resp.raise_for_status()
        return resp.json()

    def _cik(self, symbol: str) -> Optional[str]:
        path = _CACHE_DIR / "company_tickers.json"
        data = None
        if path.exists() and time.time() - path.stat().st_mtime < _TICKERS_TTL:
            try:
                data = json.loads(path.read_text())
            except ValueError:
                data = None
        if data is None:
            data = self._http_get(TICKERS_URL)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
        want = symbol.upper().replace(".", "-")
        for row in data.values():
            if row.get("ticker", "").upper() == want:
                return str(row["cik_str"]).zfill(10)
        return None

    def _series(self, cik: str, concepts: List[str]) -> Dict[str, List[Tuple[str, float]]]:
        """One SEC request per concept tag.  They are independent, so they run together (each takes ~2.5 s; six in a
        row was most of a first-time analysis).  Order of `concepts` is preserved."""
        def one(concept: str):
            try:
                return annual_series(self._http_get(CONCEPT_URL.format(cik=cik, concept=concept)))
            except NotFound:
                return None
        with ThreadPoolExecutor(max_workers=len(concepts)) as pool:
            results = list(pool.map(one, concepts))
        return {c: s for c, s in zip(concepts, results) if s}

    def _edgar(self, symbol: str) -> Optional[Dict[str, Any]]:
        cik = self._cik(symbol)
        if not cik:
            return None
        rd_all = self._series(cik, RD_CONCEPTS)
        if not rd_all:
            return {}                                     # found the company, it reports no R&D
        rd = max(rd_all.values(), key=lambda s: s[-1][0])  # the tag with the most recent fiscal year
        rev_all = self._series(cik, REVENUE_CONCEPTS)
        revenue = next((s for s in rev_all.values() if dict(s).get(rd[-1][0])), next(iter(rev_all.values()), []))
        return rd_metrics(rd, revenue) or {}

    def _openalex(self, company_name: str) -> Optional[Dict[str, Any]]:
        data = self._http_get(f"{OPENALEX}/institutions", {
            "search": company_name, "per-page": 10, "select": "id,display_name,type,works_count"})
        matches = matching_institutions(company_name, data.get("results") or [])[:5]
        if not matches:
            return None
        ids = "|".join(m["id"].rsplit("/", 1)[-1] for m in matches)
        year = datetime.now().year
        grouped = self._http_get(f"{OPENALEX}/works", {
            "filter": f"authorships.institutions.id:{ids},publication_year:{year - 6}-{year - 1}",
            "group_by": "publication_year"})
        counts = {int(g["key"]): int(g["count"]) for g in grouped.get("group_by", [])}
        trend = research_trend(counts, year)
        return {"matched_institutions": [m["display_name"] for m in matches], **(trend or {})}

    def get(self, symbol: str, company_name: Optional[str] = None) -> Dict[str, Any]:
        symbol = symbol.upper()
        from src.demo_data import is_demo_mode, innovation_summary
        if is_demo_mode():
            return innovation_summary(symbol)
        hit = _result_cache.get(symbol)
        if hit and time.time() - hit[0] < _RESULT_TTL:
            return hit[1]
        saved = _disk_read().get(symbol)
        if saved and time.time() - saved.get("t", 0) < _DISK_TTL:
            _result_cache[symbol] = (time.time(), saved["result"])
            return saved["result"]

        result: Dict[str, Any] = {"status": "unavailable", "score": None, "rd": None, "research": None,
                                  "sources": [], "reasons": []}
        def research_part():
            if not company_name:
                return None
            try:
                return self._openalex(company_name)
            except Exception:
                return None                               # supplementary; its absence must not sink the signal

        with ThreadPoolExecutor(max_workers=2) as pool:   # the two sources are independent: ask them together
            f_research = pool.submit(research_part)
            try:
                rd = self._edgar(symbol)
            except Exception as e:
                result["error"] = f"SEC EDGAR: {e}"
                return result                             # failed lookups are not cached, so a retry can succeed
            research = f_research.result()

        result["rd"], result["research"] = rd or None, research
        result["sources"] = [s for s, v in (("sec_edgar", rd), ("openalex", research)) if v]
        score = innovation_score(rd, research)
        if score is not None:
            result.update(status="ok", score=score)
            if rd and rd.get("rd_intensity_pct") is not None:
                result["reasons"].append(f"R&D is {rd['rd_intensity_pct']:.1f}% of revenue")
            if rd and rd.get("rd_growth_pct") is not None:
                result["reasons"].append(f"R&D spending {rd['rd_growth_pct']:+.0f}% year over year")
            if research and research.get("trend_pct") is not None:
                result["reasons"].append(f"research output {research['trend_pct']:+.0f}% vs the prior two years")
        elif rd is None:
            result["status"] = "not_applicable"
            result["reasons"].append("no SEC 10-K filer found for this ticker (ETF or foreign issuer?)")
        else:
            result["status"] = "not_applicable"
            result["reasons"].append("company does not report R&D expense")
            if research:
                result["reasons"].append("research output is shown for context but not scored")
        _result_cache[symbol] = (time.time(), result)
        _disk_write(symbol, result)
        return result
