"""A pure token-bucket transition. Persist it under WATCH along with XADD."""

from __future__ import annotations

import math
from typing import Mapping

from agentbox.errors import BoxError


def consume(bucket: Mapping[str, str], now: float, rps: float, burst: int) -> dict[str, float]:
    if not math.isfinite(rps) or rps <= 0 or burst < 1:
        raise ValueError("RATE_LIMIT_RPS and RATE_LIMIT_BURST must be positive")
    previous = float(bucket.get("updated", str(now)))
    balance = min(
        float(burst), float(bucket.get("tokens", str(burst))) + max(now - previous, 0.0) * rps
    )
    if balance < 1.0:
        raise BoxError("RATE_LIMITED", "Tenant rate limit reached", 429)
    return {"updated": max(now, previous), "tokens": balance - 1.0}
