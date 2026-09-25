"""
AlertManager

Simple alerting system.  Supports console and Redis-backed alerting.
"""

import json
import os
from datetime import datetime, timezone
from typing import Dict, Any, List


class AlertManager:
    def __init__(self, redis_client=None):
        self.redis = redis_client

    def send(self, level: str, message: str, meta: Dict[str, Any] = None) -> None:
        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "message": message,
            "meta": meta or {},
        }
        print(f"[ALERT {level.upper()}] {message}")
        if self.redis:
            try:
                self.redis.lpush("alerts", json.dumps(alert))
            except Exception as e:
                print(f"Failed to push alert to Redis: {e}")

    def send_buy_signal(self, symbol: str, score: float) -> None:
        self.send("info", f"BUY signal for {symbol} (score={score:.3f})", {"symbol": symbol, "score": score})

    def send_sell_signal(self, symbol: str, score: float) -> None:
        self.send("info", f"SELL signal for {symbol} (score={score:.3f})", {"symbol": symbol, "score": score})

    def send_risk_alert(self, message: str) -> None:
        self.send("warning", message)
