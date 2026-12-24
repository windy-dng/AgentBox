from prometheus_client import Counter, Gauge, Histogram

sessions_active = Gauge("agentbox_sessions_active", "Active sessions", ["template"])
pool_ready = Gauge("agentbox_pool_ready", "Ready containers", ["template"])
session_acquire_seconds = Histogram(
    "agentbox_session_acquire_seconds", "Acquire duration", ["source"]
)
execute_seconds = Histogram(
    "agentbox_execute_seconds",
    "Execution duration",
    ["status"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
)
execute_timeouts_total = Counter("agentbox_execute_timeouts_total", "Timeouts")
kernel_restarts_total = Counter("agentbox_kernel_restarts_total", "Kernel resets", ["reason"])
capacity_rejections_total = Counter("agentbox_capacity_rejections_total", "Rejected", ["reason"])
queue_depth = Gauge("agentbox_queue_depth", "Queued", ["stream"])
tasks_total = Counter("agentbox_tasks_total", "Final outcomes", ["status"])
task_duration_seconds = Histogram(
    "agentbox_task_duration_seconds",
    "End-to-end time",
    ["priority"],
    buckets=(1, 5, 10, 30, 60, 120, 300, 600, 900),
)
task_attempts = Histogram("agentbox_task_attempts", "Deliveries", buckets=(1, 2, 3, 4, 5))
task_duplicate_completions_total = Counter(
    "agentbox_task_duplicate_completions_total", "Ignored duplicate finishes"
)
llm_tokens_total = Counter("agentbox_llm_tokens_total", "Model token usage", ["direction"])
llm_latency_seconds = Histogram(
    "agentbox_llm_latency_seconds", "LLM time", ["model"], buckets=(0.1, 1, 2, 5, 10, 30, 60, 120)
)
reconcile_total = Counter("agentbox_reconcile_total", "Startup reconciliation", ["outcome"])
