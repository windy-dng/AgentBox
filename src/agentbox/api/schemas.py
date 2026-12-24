from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class NewSession(Strict):
    template: Literal["python-ds"] = "python-ds"
    idle_ttl_s: int | None = Field(None, ge=1, le=86400)


class Execute(Strict):
    code: str = Field(min_length=1, max_length=131072)
    stream: bool = False
    timeout_s: float | None = Field(None, gt=0)


class Job(Strict):
    question: str = Field(min_length=1, max_length=16384)
    files: list[str] = Field(default_factory=list, max_length=32)
    constraints: str | None = Field(None, max_length=16384)
    format: str | None = Field(None, max_length=16384)
    model: str | None = Field(None, max_length=128)
    context_strategy: Literal["full", "truncate", "structured"] | None = None
    error_feedback: bool | None = None
    max_steps: int | None = Field(None, ge=1, le=100)


class Task(Strict):
    kind: Literal["agent_run"] = "agent_run"
    priority: Literal["interactive", "batch"] = "interactive"
    payload: Job
