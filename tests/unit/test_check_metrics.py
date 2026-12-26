import asyncio
import json
from pathlib import Path

import pytest
from prometheus_client import REGISTRY, generate_latest

from agentbox.config import Settings
from agentbox.observability import metrics
from agentbox.queue.streams import TaskQueue


def test_only_committed_outcomes_count_in_metrics_and_done():
    db = pytest.importorskip("fakeredis.aioredis").FakeRedis(decode_responses=True)

    async def run() -> None:
        q = TaskQueue(Settings(namespace="counter"), db)
        try:
            await q.start()
            submitted = await q.submit("t", {"payload": {"question": "test"}})
            d = await q.receive("first", block_ms=0)
            assert d and d.tid == submitted["task_id"]
            result = {
                "status": "succeeded",
                "verification": "group_sum_matched",
                "evidence_step": 3,
                "evidence_corrections": 1,
                "group_sum_check": {"rows": 4, "groups": 2},
            }
            metric = "agentbox_answer_checks_total"
            labels = {"outcome": "group_sum_matched", "retried": "yes"}
            before = REGISTRY.get_sample_value(metric, labels) or 0
            assert await q.finish(d, result)
            assert not await q.finish(d, result)
            assert REGISTRY.get_sample_value(metric, labels) == before + 1
            events = [e async for e in q.events("t", d.tid)]
            done = events[-1][2]
            assert events[-1][1] == "done" and all(done[k] == v for k, v in result.items())
        finally:
            await db.aclose()

    asyncio.run(run())


def test_metric_labels_bounded_and_dashboard_references_active_metric():
    for status in ("succeeded", "failed"):
        metrics.record_answer_check(
            {"status": status, "error": "private-123", "verification": "private-123"}
        )
    assert b"private-123" not in generate_latest(metrics.answer_checks_total)
    dashboard = json.loads(Path("deploy/grafana/dashboards/runtime.json").read_text("utf8"))
    panels = dashboard["panels"]
    assert len(set(p["id"] for p in panels)) == len(panels)
    queries = [target["expr"] for p in panels for target in p["targets"]]
    assert sum("agentbox_answer_checks_total" in expr for expr in queries) == 2
    assert any('retried="yes"' in expr for expr in queries)
