"""
Typed results.

`Unknown` and `Error` are first-class outcomes: a stock we cannot assess is never reported as a neutral
HOLD, and a missing data source is never scored as a zero.

Verdict and Status are str enums, so they compare equal to their plain-string values ("BUY", "ok")
and serialise to JSON unchanged; existing API consumers see the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class Verdict(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    UNKNOWN = "UNKNOWN"      # not enough trustworthy data to say
    ERROR = "ERROR"          # the analysis itself failed

    @property
    def is_actionable(self) -> bool:
        """True only for a real BUY/HOLD/SELL call."""
        return self in (Verdict.BUY, Verdict.HOLD, Verdict.SELL)


class Status(str, Enum):
    OK = "ok"
    NOT_APPLICABLE = "not_applicable"   # the question doesn't apply (e.g. R&D for a bank)
    UNAVAILABLE = "unavailable"         # the source failed; we could not look


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class AnalysisResult:
    symbol: str
    verdict: Verdict
    score: Optional[float] = None                 # None means "could not be computed", never 0
    score_basis: Dict[str, Any] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    data_as_of: str = field(default_factory=utc_now_iso)
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)   # everything else the API has always returned

    def to_dict(self) -> Dict[str, Any]:
        """The dict the API/dashboard have always consumed, plus data_as_of and error."""
        return {
            **self.details,
            "symbol": self.symbol,
            "score": None if self.score is None else round(self.score, 3),
            "score_basis": self.score_basis,
            "recommendation": self.verdict,
            "reasons": self.reasons,
            "data_as_of": self.data_as_of,
            "error": self.error,
        }
