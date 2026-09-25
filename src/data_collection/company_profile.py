"""
Company identity mapping.

Maps a stock ticker (and its company name / website) to the identifiers each
collector needs:

  * GitHub organization(s)  -- repository / activity lookups
  * email domain(s)         -- attributing Linux kernel commits and MAINTAINERS
                               entries to the company

Curated entries cover the default watchlist.  For any other ticker we fall back
to a best-effort profile derived from the company website (reported by
yfinance), so the agent works generically without a hardcoded table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse


@dataclass
class CompanyProfile:
    symbol: str
    name: Optional[str] = None
    github_orgs: List[str] = field(default_factory=list)
    email_domains: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "github_orgs": self.github_orgs,
            "email_domains": self.email_domains,
        }


# Curated mapping: ticker -> canonical name, GitHub orgs, Linux email domains.
_PROFILES: Dict[str, Dict] = {
    "MSFT": {"name": "Microsoft", "orgs": ["microsoft", "Azure", "dotnet"], "domains": ["microsoft.com"]},
    "GOOGL": {"name": "Alphabet", "orgs": ["google", "googlecloudplatform", "chromium"], "domains": ["google.com", "chromium.org"]},
    "GOOG": {"name": "Alphabet", "orgs": ["google", "googlecloudplatform", "chromium"], "domains": ["google.com", "chromium.org"]},
    "IBM": {"name": "IBM", "orgs": ["IBM"], "domains": ["ibm.com", "linux.ibm.com", "us.ibm.com"]},
    "NVDA": {"name": "NVIDIA", "orgs": ["NVIDIA"], "domains": ["nvidia.com"]},
    "INTC": {"name": "Intel", "orgs": ["intel"], "domains": ["intel.com", "linux.intel.com"]},
    "AMZN": {"name": "Amazon", "orgs": ["aws", "amzn"], "domains": ["amazon.com"]},
    "META": {"name": "Meta", "orgs": ["facebook", "meta"], "domains": ["fb.com", "meta.com"]},
    "TSLA": {"name": "Tesla", "orgs": ["teslamotors"], "domains": ["tesla.com"]},
    "ORCL": {"name": "Oracle", "orgs": ["oracle"], "domains": ["oracle.com"]},
    "CRM": {"name": "Salesforce", "orgs": ["salesforce"], "domains": ["salesforce.com"]},
    "CSCO": {"name": "Cisco", "orgs": ["cisco"], "domains": ["cisco.com"]},
    "QCOM": {"name": "Qualcomm", "orgs": ["quic"], "domains": ["quicinc.com", "qualcomm.com"]},
    "AMD": {"name": "AMD", "orgs": ["ROCm", "GPUOpen"], "domains": ["amd.com"]},
    "DELL": {"name": "Dell", "orgs": ["dell"], "domains": ["dell.com"]},
    "HPE": {"name": "HPE", "orgs": ["HewlettPackard"], "domains": ["hpe.com"]},
    "RHT": {"name": "Red Hat", "orgs": ["redhat-developer", "RedHatOfficial"], "domains": ["redhat.com"]},
    "SUSE": {"name": "SUSE", "orgs": ["SUSE"], "domains": ["suse.com", "suse.de"]},
}


def _domain_from_website(website: Optional[str]) -> Optional[str]:
    """Extract a bare domain (e.g. 'nvidia.com') from a URL like https://www.nvidia.com/."""
    if not website:
        return None
    url = website if "://" in website else "https://" + website
    host = urlparse(url).netloc
    if host.startswith("www."):
        host = host[4:]
    return host.lower() or None


def get_profile(
    symbol: str,
    company_name: Optional[str] = None,
    website: Optional[str] = None,
) -> CompanyProfile:
    """Return a CompanyProfile, preferring curated data, else deriving a fallback."""
    sym = (symbol or "").upper()
    curated = _PROFILES.get(sym)

    if curated is not None:
        return CompanyProfile(
            symbol=sym,
            name=curated.get("name") or company_name,
            github_orgs=list(curated.get("orgs", [])),
            email_domains=list(curated.get("domains", [])),
        )

    domains: List[str] = []
    derived = _domain_from_website(website)
    if derived:
        domains.append(derived)

    orgs: List[str] = []
    if company_name:
        slug = "".join(c for c in company_name.lower() if c.isalnum())
        if slug:
            orgs.append(slug)

    return CompanyProfile(symbol=sym, name=company_name, github_orgs=orgs, email_domains=domains)


PROFILE_MAP = {k: v["name"] for k, v in _PROFILES.items()}