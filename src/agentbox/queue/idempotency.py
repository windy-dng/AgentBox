"""Request identities are scoped to a tenant and bound to an exact task body."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentbox.errors import BoxError


def canonical(obj: Any) -> str:
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def request_key(tenant: str, key: str) -> str:
    if not 1 <= len(key) <= 256 or any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise BoxError("INVALID_KEY", "Idempotency-Key must contain 1-256 visible ASCII characters")
    return "idem:" + digest([tenant, key])


def existing_task(raw: str, fingerprint: str) -> str:
    item = json.loads(raw)
    if item["fingerprint"] != fingerprint:
        raise BoxError("IDEMPOTENCY_CONFLICT", "Key already used for a different request", 409)
    return str(item["task_id"])
