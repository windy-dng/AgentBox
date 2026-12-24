from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore", populate_by_name=True, hide_input_in_errors=True
    )
    agentbox_api_keys: str = Field(default="", repr=False)
    sandbox_image: str = "agentbox-sandbox:latest"
    sandbox_mem_mb: int = Field(1024, ge=128)
    sandbox_cpus: float = Field(1, gt=0)
    sandbox_disk_mb: int = Field(512, ge=8)
    sandbox_pids_limit: int = Field(128, ge=8)
    output_cap_bytes: int = Field(1048576, ge=256, le=16777216)
    max_exec_timeout_s: float = Field(120, gt=0)
    default_exec_timeout_s: float = Field(30, gt=0)
    interrupt_grace_s: float = Field(3, gt=0)
    max_file_bytes: int = Field(16777216, gt=0)
    pool_enabled: bool = False
    pool_target_size: int = Field(8, ge=0)
    pool_max_total: int = Field(64, gt=0)
    create_concurrency: int = Field(8, gt=0)
    acquire_timeout_s: float = Field(5, gt=0)
    release_policy: Literal["destroy", "reset"] = "destroy"
    default_idle_ttl_s: int = Field(600, gt=0)
    max_sessions_per_tenant: int = Field(16, gt=0)
    redis_url: str = Field("redis://redis:6379/0", repr=False)
    namespace: str = Field("agentbox", pattern=r"^[a-zA-Z0-9_-]+$")
    runtime_url: str = "http://runtime:8000"
    worker_metrics_port: int = Field(9101, gt=0, lt=65536)
    claim_idle_ms: int = Field(30000, gt=0)
    max_attempts: int = Field(3, ge=1)
    max_queue_depth: int = Field(500, gt=0)
    task_event_limit: int = Field(2000, gt=0)
    admission_enabled: bool = True
    rate_limit_rps: float = Field(20, gt=0)
    rate_limit_burst: int = Field(40, gt=0)
    data_dir: Path = Path("/data")
    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_api_key: str = Field("", repr=False)
    llm_model: str = "Qwen2.5-Coder-7B-Instruct"
    llm_timeout_s: float = Field(60, gt=0)
    llm_allow_remote: bool = False
    scripted: bool = Field(False, validation_alias="AGENTBOX_SCRIPTED")
    agent_mode: Literal["tools", "codeblock"] = "tools"
    context_strategy: Literal["full", "truncate", "structured"] = "structured"
    error_feedback: bool = True
    max_steps: int = Field(10, ge=1, le=100)
    token_budget: int = Field(60000, gt=0)
    head_chars: int = Field(2000, ge=0)
    tail_chars: int = Field(1000, ge=0)
    repeat_limit: int = Field(2, ge=1)

    @property
    def api_keys(self) -> dict[str, str]:
        import re

        pairs = {}
        for entry in self.agentbox_api_keys.split(","):
            if not entry.strip():
                continue
            key, _, tenant = entry.strip().partition(":")
            if (
                not re.fullmatch(r"[A-Za-z0-9._-]{1,96}", tenant)
                or tenant in {".", ".."}
                or not key
                or not key.isascii()
                or any(c.isspace() for c in key)
                or key in pairs
            ):
                raise ValueError("Invalid AGENTBOX_API_KEYS mapping")
            pairs[key] = tenant
        return pairs

    @model_validator(mode="after")
    def limits(self) -> Self:
        if self.default_exec_timeout_s > self.max_exec_timeout_s:
            raise ValueError("default timeout exceeds maximum")
        if self.pool_enabled and self.pool_target_size > self.pool_max_total:
            raise ValueError("warm target exceeds capacity")
        self.api_keys
        return self
