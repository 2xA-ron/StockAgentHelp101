"""
PatentsCollector

Fetches real USPTO patent data from the PatentsView public API (free, no key).

NOTE (2026-09): search.patentsview.org no longer resolves in DNS -- the legacy PatentsView API
was retired.  Every call therefore reports status "unavailable" and the score simply excludes
patents.  A replacement (USPTO Open Data Portal) needs an API key and a different query format.

Endpoint: https://search.patentsview.org/api/v1/patent/

We query patents assigned to the company and measure how many of the most
recent grants/samples mention "Linux" in their title or abstract -- a real,
defensible "Linux-related patents" signal.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
import requests


class PatentsCollector:
    BASE_URL = "https://search.patentsview.org/api/v1/patent/"

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()
        self.session.headers["Accept"] = "application/json"

    def get_company_patents(self, company: str, per_page: int = 50) -> Dict[str, Any]:
        """Return patent stats for an assignee (company), including Linux-related counts."""
        from src.demo_data import is_demo_mode, patent_filings
        if is_demo_mode():
            return patent_filings(company)
        result: Dict[str, Any] = {
            "source": "patentsview_api",
            "status": "unavailable",
            "total_patents": None,
            "linux_related_patents": None,
            "sample_size": 0,
        }
        if not company:
            return result

        try:
            params = {
                "q": json.dumps({"assignee_organization": company}),
                "f": json.dumps(["patent_id", "patent_title", "patent_abstract", "patent_date"]),
                "o": json.dumps({"page": 1, "per_page": per_page}),
            }
            resp = self.session.get(self.BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:  # network / DNS / parse issues -> honest "unavailable"
            result["error"] = str(e)
            return result

        patents: List[Dict] = data.get("patents") or data.get("results") or []
        total = (
            data.get("total_patent_count")
            or data.get("count")
            or data.get("total_patents")
        )

        linux_hits = 0
        for p in patents:
            text = " ".join(
                str(p.get(k) or "") for k in ("patent_title", "patent_abstract")
            ).lower()
            if "linux" in text:
                linux_hits += 1

        result["total_patents"] = total
        result["linux_related_patents"] = linux_hits
        result["sample_size"] = len(patents)
        result["status"] = "ok"
        return result