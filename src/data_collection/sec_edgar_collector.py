"""
SECEdgarCollector

Fetches SEC filings via the SEC EDGAR public API.
No API key required, but the SEC requires a user-agent with contact info.
"""

import os
import time
from typing import Dict, Any, List
import requests


class SECEdgarCollector:
    def __init__(self, user_agent: str = None):
        self.user_agent = user_agent or os.getenv(
            "SEC_USER_AGENT", "StockHelpAgent101 contact@example.com"
        )
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        })
        self.base_url = "https://www.sec.gov/Archives/edgar/daily-index"
        self.search_url = "https://www.sec.gov/cgi-bin/browse-edgar"
        self.submissions_url = "https://www.sec.gov/Archives/edgar"

    def get_company_filings(self, cik: str) -> Dict[str, Any]:
        """Fetch recent submissions for a CIK (10-digit Central Index Key)."""
        cik = cik.zfill(10)
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_company_concepts(self, cik: str, taxonomy: str = "us-gaap", concept: str = "Revenues") -> Dict[str, Any]:
        """Fetch XBRL concept data for a company."""
        cik = cik.zfill(10)
        url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{concept}.json"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def search_company(self, name: str) -> List[Dict[str, Any]]:
        """Search SEC company tickers file for a company name or ticker."""
        url = "https://www.sec.gov/files/company_tickers.json"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        matches = []
        query = name.lower()
        for item in data.values():
            if query in item.get("title", "").lower() or query == item.get("ticker", "").lower():
                matches.append(item)
        return matches

    def get_financial_summary(self, symbol: str) -> Dict[str, Any]:
        """
        Lightweight wrapper: search for the symbol and return filings summary.
        """
        from src.demo_data import is_demo_mode, sec_financial_summary
        if is_demo_mode():
            return sec_financial_summary(symbol)
        matches = self.search_company(symbol)
        if not matches:
            return {"error": "No SEC match found", "symbol": symbol}
        cik = str(matches[0]["cik_str"])
        filings = self.get_company_filings(cik)
        return {
            "symbol": symbol,
            "cik": cik,
            "company_name": matches[0].get("title"),
            "recent_filings": filings.get("filings", {}).get("recent", {}),
            "source": "sec_edgar_api",
        }
