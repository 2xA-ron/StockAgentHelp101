"""
GitHubCollector

Fetches real Linux-related data from GitHub's REST API:

  * company repository / activity data
  * Linux kernel attribution -- MAINTAINERS counts and a recent-commit sample
    from torvalds/linux (attributed to companies by author email domain)
  * cloud-native / Linux-ecosystem repository detection

Set GITHUB_TOKEN in .env to raise the anonymous rate limit (60 req/hr -> 5000/hr).
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional
import requests


EMAIL_RE = re.compile(r"[\w.+-]+@([\w.-]+)")

CLOUD_NATIVE_KEYWORDS = (
    "linux", "kubernetes", "k8s", "cloud-native", "cncf", "container",
    "openstack", "kernel", "ebpf", "cni", "kube", "istio", "prometheus",
    "helm", "ansible", "redhat", "gnome", "qemu", "kvm",
)

# Approximate number of commits merged into torvalds/linux per year.
ANNUAL_KERNEL_COMMITS = 74000
_KERNEL_SAMPLE_PAGES = 3


def usable_token(token: Optional[str]) -> Optional[str]:
    """A real token, or None.  The .env.example placeholder must not be sent as a credential."""
    token = (token or "").strip()
    if not token or "your_token" in token.lower() or token.lower().startswith("your_"):
        return None
    return token


class GitHubCollector:
    def __init__(self, token: Optional[str] = None):
        self.token = usable_token(token or os.getenv("GITHUB_TOKEN"))
        self.session = requests.Session()
        self.session.headers["Accept"] = "application/vnd.github+json"
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"
        self.base_url = "https://api.github.com"
        self.raw_url = "https://raw.githubusercontent.com"

    def _get(self, url: str, params: Optional[Dict] = None, headers: Optional[Dict] = None):
        resp = self.session.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code == 401 and self.token:
            # Expired/revoked token: fall back to anonymous access (lower rate limit) rather than failing.
            print("[github] GITHUB_TOKEN was rejected (401); continuing unauthenticated at 60 requests/hour")
            self.token = None
            self.session.headers.pop("Authorization", None)
            resp = self.session.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code == 403 and "rate limit" in resp.text.lower():
            raise RuntimeError("GitHub API rate limit exceeded")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------ repositories
    def search_repositories(self, query: str, per_page: int = 100) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for page in range(1, 6):
            data = self._get(
                f"{self.base_url}/search/repositories",
                params={"q": query, "per_page": per_page, "page": page,
                        "sort": "updated", "order": "desc"},
            )
            if not data:
                break
            items = data.get("items", [])
            if not items:
                break
            results.extend(items)
            if len(items) < per_page:
                break
            time.sleep(0.5)
        return results

    def get_org_repositories(self, org: str) -> List[Dict[str, Any]]:
        repos: List[Dict[str, Any]] = []
        page = 1
        while True:
            data = self._get(
                f"{self.base_url}/orgs/{org}/repos",
                params={"per_page": 100, "page": page},
            )
            if data is None:
                return []
            if not data:
                break
            repos.extend(data)
            if len(data) < 100:
                break
            page += 1
        return repos

    def get_repo_commits(self, owner: str, repo: str, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
        commits: List[Dict[str, Any]] = []
        params: Dict[str, Any] = {"per_page": 100}
        if since:
            params["since"] = since.isoformat()
        for page in range(1, 6):
            params["page"] = page
            data = self._get(f"{self.base_url}/repos/{owner}/{repo}/commits", params=params)
            if not data:
                break
            commits.extend(data)
            if len(data) < 100:
                break
        return commits

# ------------------------------------------------------- kernel attribution
    def sample_kernel_commit_domains(self, pages: int = _KERNEL_SAMPLE_PAGES) -> tuple:
        """Sample recent torvalds/linux commits and count author email domains.

        Returns (domain_counts: Dict[str, int], sample_total: int).
        """
        counts: Dict[str, int] = {}
        total = 0
        for page in range(1, pages + 1):
            data = self._get(
                f"{self.base_url}/repos/torvalds/linux/commits",
                params={"per_page": 100, "page": page},
            )
            if not data:
                break
            for c in data:
                email = (c.get("commit", {}).get("author", {}) or {}).get("email") or ""
                m = EMAIL_RE.search(email)
                if m:
                    domain = m.group(1).lower()
                    counts[domain] = counts.get(domain, 0) + 1
                    total += 1
            if len(data) < 100:
                break
            time.sleep(0.2)
        return counts, total

    def get_kernel_maintainer_domains(self) -> Dict[str, int]:
        """Count MAINTAINERS 'M:' entries by email domain from torvalds/linux."""
        resp = self.session.get(
            f"{self.raw_url}/torvalds/linux/master/MAINTAINERS", timeout=60
        )
        resp.raise_for_status()
        counts: Dict[str, int] = {}
        for line in resp.text.splitlines():
            if line.startswith("M:"):
                for m in EMAIL_RE.finditer(line):
                    domain = m.group(1).lower()
                    counts[domain] = counts.get(domain, 0) + 1
        return counts

    def get_kernel_contribution_stats(self, domains: List[str]) -> Dict[str, Any]:
        """Combine recent commit share + MAINTAINERS counts for the given domains."""
        from src.demo_data import is_demo_mode, kernel_contribution_stats
        if is_demo_mode():
            return kernel_contribution_stats()
        domains = [d.lower() for d in domains if d]
        result: Dict[str, Any] = {
            "source": "github_torvalds_linux",
            "status": "unavailable",
            "recent_commit_share_pct": None,
            "commits_last_12m": None,
            "maintained_subsystems": None,
            "maintainer_entries_total": None,
            "sample_size": None,
        }

        try:
            commit_domains, total = self.sample_kernel_commit_domains()
            if total:
                company_commits = sum(commit_domains.get(d, 0) for d in domains)
                share = company_commits / total * 100
                result["recent_commit_share_pct"] = round(share, 3)
                result["commits_last_12m"] = int(round(share / 100 * ANNUAL_KERNEL_COMMITS))
                result["sample_size"] = total
                result["status"] = "ok"
        except Exception as e:
            result["commit_error"] = str(e)

        try:
            maint = self.get_kernel_maintainer_domains()
            result["maintained_subsystems"] = sum(maint.get(d, 0) for d in domains)
            result["maintainer_entries_total"] = sum(maint.values())
            if result.get("status") == "unavailable":
                result["status"] = "ok"
        except Exception as e:
            result["maintainer_error"] = str(e)

        return result

    # ----------------------------------------------------- company + cloud-native
    def get_company_activity(self, company: str, orgs: Optional[List[str]] = None) -> Dict[str, Any]:
        """Aggregate Linux/cloud-related GitHub activity for a company's orgs."""
        from src.demo_data import is_demo_mode, github_activity
        if is_demo_mode():
            return github_activity(company)
        repos: List[Dict[str, Any]] = []
        used_orgs: List[str] = []
        for org in (orgs or []):
            try:
                found = self.get_org_repositories(org)
                if found:
                    used_orgs.append(org)
                    repos.extend(found)
            except Exception:
                continue
        if not repos and orgs:
            repos = self.search_repositories(f"{orgs[0]} linux")
        if not repos:
            repos = self.search_repositories(f"{company} linux")

        total_stars = sum(r.get("stargazers_count") or 0 for r in repos)
        total_forks = sum(r.get("forks_count") or 0 for r in repos)
        language_counts: Dict[str, int] = {}
        cloud_native = 0
        for repo in repos:
            lang = repo.get("language")
            if lang:
                language_counts[lang] = language_counts.get(lang, 0) + 1
            text = " ".join(filter(None, [
                repo.get("name") or "",
                repo.get("description") or "",
                repo.get("language") or "",
                " ".join(repo.get("topics") or []),
            ])).lower()
            if any(k in text for k in CLOUD_NATIVE_KEYWORDS):
                cloud_native += 1

        since = datetime.now(timezone.utc) - timedelta(days=365)
        recent_commits = 0
        for repo in repos[:10]:
            owner = (repo.get("owner") or {}).get("login")
            name = repo.get("name")
            if owner and name:
                try:
                    recent_commits += len(self.get_repo_commits(owner, name, since))
                except Exception:
                    pass

        return {
            "repositories_scanned": len(repos),
            "organizations": used_orgs,
            "stars_on_linux_repos": total_stars,
            "recent_commits": recent_commits,
            "total_forks": total_forks,
            "cloud_native_repos": cloud_native,
            "cloud_native_fraction": round(cloud_native / len(repos), 4) if repos else 0.0,
            "top_languages": language_counts,
            "source": "github_api",
            "status": "ok" if repos else "unavailable",
        }