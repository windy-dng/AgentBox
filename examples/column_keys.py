"""Historical v1.3.1 example. New CodeAct sessions install the helper with the preview."""

from __future__ import annotations

from typing import Protocol

from agentbox.agent.column_keys import USAGE, column_keys, definition

__all__ = ["USAGE", "column_keys", "definition", "prepare"]


class PythonSession(Protocol):
    async def execute(self, code: str) -> dict: ...


async def prepare(session: PythonSession, payload: dict) -> dict:
    """Install the helper before CodeAct starts in the same fresh, non-resumed kernel."""
    prior = payload.get("constraints")
    if prior is not None and not isinstance(prior, str):
        raise TypeError("Expected text constraints")
    constraints = f"{prior}\n{USAGE}" if prior else USAGE
    if len(constraints) > 16384:
        raise ValueError("Column instructions exceed the job constraint limit")
    outcome = await session.execute(definition())
    if outcome.get("status") != "ok" or outcome.get("restarted"):
        raise RuntimeError("Could not prepare column lookup in this session")
    job = {**payload, "constraints": constraints}
    if job.get("files"):
        # Callers of this legacy setup already installed the function manually.
        job["column_matching"] = False
    return job
