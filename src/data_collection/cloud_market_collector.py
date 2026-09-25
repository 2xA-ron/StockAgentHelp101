"""
CloudMarketCollector

Computes a real, per-company Linux / cloud-native presence score from the
company's GitHub repositories.  This replaces the old hardcoded AWS/Azure/GCP
market-share table, which described cloud providers rather than the company
being analyzed.
"""

from __future__ import annotations

from typing import Dict, List, Optional

CLOUD_NATIVE_KEYWORDS = (
    "linux", "kubernetes", "k8s", "cloud-native", "cncf", "container",
    "openstack", "kernel", "ebpf", "cni", "kube", "istio", "prometheus",
    "helm", "ansible", "qemu", "kvm",
)


class CloudMarketCollector:
    @staticmethod
    def _repo_text(repo: Dict) -> str:
        return " ".join(filter(None, [
            repo.get("name") or "",
            repo.get("description") or "",
            repo.get("language") or "",
            " ".join(repo.get("topics") or []),
        ])).lower()

    @classmethod
    def cloud_native_fraction(cls, repos: List[Dict]) -> float:
        """Return the fraction of repos that are Linux / cloud-native."""
        if not repos:
            return 0.0
        hits = sum(1 for r in repos if any(k in cls._repo_text(r) for k in CLOUD_NATIVE_KEYWORDS))
        return round(hits / len(repos), 4)

    def get_overall_linux_cloud_score(self, repos: Optional[List[Dict]] = None) -> float:
        return self.cloud_native_fraction(repos or [])