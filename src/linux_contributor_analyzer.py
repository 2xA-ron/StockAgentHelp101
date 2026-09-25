"""
LinuxContributorAnalyzer

Collects a company's real Linux-ecosystem footprint by wiring together:

  * GitHub org activity + cloud-native detection (GitHub API)
  * Linux kernel attribution (torvalds/linux MAINTAINERS + recent-commit sample)
  * Linux-related patents (PatentsView / USPTO)
  * Linux usage & company mentions (Stack Exchange)

Every collector returns real data plus a per-source "status", so nothing is
silently fabricated -- unavailable sources are reported, never faked.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.data_collection.company_profile import CompanyProfile, get_profile
from src.data_collection.github_collector import GitHubCollector
from src.data_collection.patents_collector import PatentsCollector
from src.data_collection.stackoverflow_collector import StackOverflowCollector


def source_available(section: Optional[Dict[str, Any]]) -> bool:
    """False when a collector reported that it could not fetch data (as opposed to fetching a real zero)."""
    return isinstance(section, dict) and section.get("status") not in ("unavailable", "error")


class LinuxContributorAnalyzer:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.github = GitHubCollector()
        self.patents = PatentsCollector()
        self.stackoverflow = StackOverflowCollector()

    def get_data(self, company: str, profile: Optional[CompanyProfile] = None) -> Dict[str, Any]:
        """Return a unified dictionary of real Linux-related metrics."""
        profile = profile or get_profile(company, company)
        name = profile.name or company

        github_activity = self.get_github_activity(name, profile)
        kernel = self.get_kernel_contributions(name, profile)
        patents = self.get_patent_filings(name)
        stackoverflow = self.stackoverflow.get_linux_usage_trend(name)
        cloud_score = float(github_activity.get("cloud_native_fraction") or 0.0)
        market = self.get_market_position(github_activity, kernel, patents)

        return {
            "company": company,
            "profile": profile.as_dict(),
            "kernel_contributions": kernel,
            "github_activity": github_activity,
            "patent_filings": patents,
            "market_position": market,
            "stackoverflow": stackoverflow,
            "cloud_linux_score": cloud_score,
        }

    def get_kernel_contributions(self, company: str, profile: Optional[CompanyProfile] = None) -> Dict[str, Any]:
        """Real kernel attribution: recent commit share + MAINTAINERS counts."""
        domains = profile.email_domains if profile else []
        if not domains:
            slug = "".join(c for c in company.lower() if c.isalnum())
            domains = [f"{slug}.com"] if slug else []

        stats = self.github.get_kernel_contribution_stats(domains)
        return {
            "commits_last_12m": stats.get("commits_last_12m"),
            "recent_commit_share_pct": stats.get("recent_commit_share_pct"),
            "sample_size": stats.get("sample_size"),
            "maintained_subsystems": stats.get("maintained_subsystems"),
            "maintainer_entries_total": stats.get("maintainer_entries_total"),
            "domains": domains,
            "source": stats.get("source"),
            "status": stats.get("status"),
            "error": stats.get("commit_error") or stats.get("maintainer_error"),
        }

    def get_github_activity(self, company: str, profile: Optional[CompanyProfile] = None) -> Dict[str, Any]:
        orgs = profile.github_orgs if profile else []
        try:
            return self.github.get_company_activity(company, orgs=orgs)
        except Exception as e:  # pragma: no cover - network dependent
            return {
                "repositories_scanned": 0,
                "organizations": [],
                "stars_on_linux_repos": 0,
                "recent_commits": 0,
                "total_forks": 0,
                "cloud_native_repos": 0,
                "cloud_native_fraction": 0.0,
                "top_languages": {},
                "source": "github_api",
                "status": "unavailable",
                "error": str(e),
            }

    def get_patent_filings(self, company: str) -> Dict[str, Any]:
        result = self.patents.get_company_patents(company)
        return {
            "linux_related_patents": result.get("linux_related_patents"),
            "total_patents": result.get("total_patents"),
            "sample_size": result.get("sample_size"),
            "source": result.get("source"),
            "status": result.get("status"),
            "error": result.get("error"),
        }

    def get_market_position(
        self,
        github_activity: Optional[Dict[str, Any]] = None,
        kernel: Optional[Dict[str, Any]] = None,
        patents: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compute ecosystem relevance (0-1) from real, bounded signals."""
        github_activity = github_activity or {}
        kernel = kernel or {}
        patents = patents or {}

        # (weight, signal) for each source that actually responded.  A failed source is left out and the
        # remaining weights are renormalised -- it must not count as a zero.
        parts = []
        if source_available(github_activity):
            cloud_native = min(1.0, float(github_activity.get("cloud_native_fraction") or 0.0) * 2)
            repos = github_activity.get("repositories_scanned") or 0
            parts += [(0.30, cloud_native), (0.25, min(1.0, repos / 100.0))]
        if source_available(kernel):
            parts.append((0.30, min(1.0, (kernel.get("commits_last_12m") or 0) / 5000.0)))
        if source_available(patents):
            parts.append((0.15, min(1.0, (patents.get("linux_related_patents") or 0) / 50.0)))

        weight = sum(w for w, _ in parts)
        score = round(sum(w * v for w, v in parts) / weight, 4) if weight else None
        return {
            "ecosystem_relevance_score": score,
            "cloud_linux_adoption_score": round(float(github_activity.get("cloud_native_fraction") or 0.0), 4)
            if source_available(github_activity) else None,
            "sources_used": len(parts),
            "status": "ok" if parts else "unavailable",
            "source": "computed_from_real_signals",
        }


if __name__ == "__main__":
    analyzer = LinuxContributorAnalyzer()
    print(analyzer.get_data("NVIDIA", get_profile("NVDA", "NVIDIA")))