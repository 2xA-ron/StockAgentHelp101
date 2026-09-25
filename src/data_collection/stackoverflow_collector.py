"""
StackOverflowCollector

Collects real Stack Overflow signals via the public Stack Exchange API
(free; 300 requests/day without a key).
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import requests


class StackOverflowCollector:
    API = "https://api.stackexchange.com/2.3"

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()

    def _get(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params)
        params.setdefault("site", "stackoverflow")
        resp = self.session.get(f"{self.API}/{method}", params=params, timeout=30)
        if resp.status_code == 400:  # throttle / bad request -> report it
            return {"error_message": resp.json().get("error_message")}
        resp.raise_for_status()
        return resp.json()

    def get_linux_usage_trend(self, company: Optional[str] = None) -> Dict[str, Any]:
        """Real Linux-tagged question volume plus a company's Linux mentions."""
        from src.demo_data import is_demo_mode, stackoverflow_usage_trend
        if is_demo_mode():
            return stackoverflow_usage_trend(company)
        result: Dict[str, Any] = {
            "source": "stackexchange_api",
            "status": "unavailable",
            "linux_tagged_questions": None,
            "company_mentions": None,
        }
        try:
            data = self._get("search/advanced", {
                "order": "desc", "sort": "creation", "tagged": "linux",
                "pagesize": 1, "filter": "total",
            })
            result["linux_tagged_questions"] = data.get("total")
            result["quota_remaining"] = data.get("quota_remaining")
            result["status"] = "ok"
        except Exception as e:  # pragma: no cover - network dependent
            result["error"] = str(e)

        if company:
            try:
                data = self._get("search/advanced", {
                    "order": "desc", "sort": "relevance", "tagged": "linux",
                    "q": company, "pagesize": 1, "filter": "total",
                })
                result["company_mentions"] = data.get("total")
                if result.get("status") == "unavailable":
                    result["status"] = "ok"
            except Exception as e:  # pragma: no cover - network dependent
                result["mention_error"] = str(e)

        return result

    def get_linux_sentiment(self, company: Optional[str] = None) -> Dict[str, Any]:
        """Derive an activity signal from recent Linux questions."""
        from src.demo_data import is_demo_mode, stackoverflow_sentiment
        if is_demo_mode():
            return stackoverflow_sentiment(company)
        result: Dict[str, Any] = {
            "source": "stackexchange_api",
            "status": "unavailable",
            "adoption_trend": None,
        }
        try:
            data = self._get("questions", {
                "order": "desc", "sort": "activity", "tagged": "linux",
                "pagesize": 50,
            })
            items = data.get("items", [])
            answered = sum(1 for q in items if q.get("is_answered"))
            result["recent_questions"] = len(items)
            result["answered_share"] = round(answered / len(items), 4) if items else None
            result["adoption_trend"] = "active" if items else "inactive"
            result["status"] = "ok"
        except Exception as e:  # pragma: no cover - network dependent
            result["error"] = str(e)
        return result