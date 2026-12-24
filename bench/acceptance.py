"""Recompute the three small, isolated system checks. No Docker or network calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median

from .light import _metrics, _summarized

STAGES = ("recovery", "light", "mcp")


def check(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def recovered(data: dict) -> list[dict]:
    rounds = data["rounds"]
    check(len(rounds) == 3, "Expected three recovery rounds")
    samples = []
    for r in rounds:
        rt = r["runtime"]
        check(
            rt["same_container"]
            and rt["value"] == 173
            and rt["generation"] > 0
            and rt["ready_and_read_ms"] > 0,
            "Runtime evidence mismatch",
        )
        check([w["fault"] for w in r["workers"]] == ["clean", "dirty", "kernel"], "Missing fault")
        for w in r["workers"]:
            dirty = w["fault"] == "dirty"
            check(
                w["exit"] == (74 if dirty else 73)
                and w["dirty"] == dirty
                and w["attempts"] == 2
                and w["submissions"] == 8
                and w["distinct_tasks"] == 1
                and w["pending_after"] == 0
                and w["duplicate_ignored"]
                and w["sse_resume"]
                and w["done"] == w["events"].count("done") == 1
                and w["events"][-1] == "done"
                and w["events"].count("running") == 2
                and w["stale_operations_rejected"] == 3
                and w["events"].count("replayed")
                == w["replay_events"]
                == int(w["fault"] != "clean")
                and w["observed_cell"] == "42 1"
                and w["answer"] == 42
                and 0 < w["claim_ms"] <= w["worker_exit_to_result_check_ms"],
                "Worker evidence mismatch",
            )
            if w["fault"] == "kernel":
                k = w["kernel"]
                check(
                    k["after"] > k["before"]
                    and k["variable_lost"]
                    and k["probe"] == 42
                    and k["status"] == "kernel_died",
                    "Missing kernel recovery evidence",
                )
            samples.append(w)
    check(len({w["task_id"] for w in samples}) == 9, "Duplicate recovery cases")
    return samples


def measured(case: dict, source: str | None, width: int) -> dict:
    check(len(case["rounds"]) == 3 and case["warmup"]["status"] == "ok", "Missing trials")
    check(case["concurrency"] == width and case["expected_source"] == source, "Wrong case")
    for rnd in case["rounds"]:
        rows = rnd["records"]
        check(len(rows) == (2 if source else width), "Wrong sample size")
        for r in rows:
            check(r["ms"] > 0, "Invalid time")
            if r["status"] == "ok" and not source:
                check(
                    r["verified"]
                    and r["accepted"]
                    and r["done_events"] == 1
                    and r["answer_matches"]
                    and r["stdout_matches"]
                    and r["scripted"]
                    and r["attempts"] == 1
                    and r["executed_cells"] == 1,
                    "No proof of successful execution",
                )
            if r.get("rejected"):
                check(
                    width == 8 and r["http_status"] == 429 and not r.get("accepted"),
                    "Unexpected rejection",
                )
        check(
            _metrics(rows, rnd["metrics"]["elapsed_s"]) == rnd["metrics"], "Round summary mismatch"
        )
    rebuilt = _summarized(case["rounds"], case["warmup"], width, source)
    check(rebuilt == case and case["passed"], "Case mismatch")
    return rebuilt["totals"]


def mcp_results(data: dict) -> None:
    calls = [
        "create_session",
        "upload_file",
        "execute_code",
        "execute_code",
        "download_file",
        "download_file",
        "close_session",
    ]
    check(
        data["client"] == "mcp.ClientSession"
        and data["transport"] == "stdio"
        and data["server"] == "FastMCP"
        and data["successful_calls"] == calls
        and data["tools"] == sorted(set(calls))
        and data["state_retained"]
        and data["invalid_path_rejected"]
        and data["closed_session_rejected"]
        and data["post_close_http_status"] == 404
        and data["row_count"] == 2
        and data["total"] == 10,
        "MCP handshake, state or closure mismatch",
    )
    for key, raw in (("input", b"group,value\nA,3\nB,7\n"), ("output", b"10\n")):
        check(data[key + "_sha256"] == hashlib.sha256(raw).hexdigest(), "MCP bytes mismatch")


def render(paths: list[Path]) -> str:
    selected = {}
    for p in sorted(paths):
        check(not p.is_symlink(), "Unexpected evidence link")
        b = json.loads(p.read_bytes())
        stage = b.get("stage")
        if stage in STAGES and b.get("passed"):
            selected[stage] = (p, b)
    check(set(selected) == set(STAGES), "All three stages need passing records")
    for _, b in selected.values():
        check(
            b["cleanup"] == "completed"
            and b["remaining"] == {"containers": 0, "volumes": 0}
            and b["data"]["passed"]
            and b["llm_calls"] == 0,
            "Incomplete cleanup or execution",
        )
        check(
            all(
                b[k] == selected["recovery"][1][k]
                for k in ["images", "environment", "source_sha256", "redis_version"]
            ),
            "Different tested stack",
        )
    a, t, m = [selected[k][1]["data"] for k in STAGES]
    w = recovered(a)
    mcp_results(m)
    cold = measured(t["cold"]["acquire"], "cold", 1)
    warm = measured(t["pooled"]["acquire"], "warm", 1)
    trials = t["cold"]["tasks"]
    metrics = [measured(case, None, n) for case, n in zip(trials, [1, 2, 4, 8], strict=True)]

    def times(key: str) -> float:
        return median(row[key] for row in w)

    passed = sum(x["success"] for x in metrics)
    refused = sum(x["capacity_rejected"] for x in metrics)
    total = sum(x["n"] for x in metrics)
    check(passed + refused == total, "Unaccounted requests")
    mem = t["resources"]["summary"]["memory_mib"]
    cpu = t["resources"]["summary"]["cpu_percent"]
    for key, entry in (("memory_mib", mem), ("cpu_percent", cpu)):
        vals = [r[key] for r in t["resources"]["samples"] if r[key] is not None]
        check(
            entry["n"] == len(vals) and entry["maximum"] == max(vals, default=None),
            "Resource sample mismatch",
        )
    env = selected["recovery"][1]["environment"]
    lines = [
        "# AgentBox 本地系统验收",
        "",
        f"三轮故障注入中，{len(w)} 个中断任务都完成了接管，每个任务只有一次终态。压测提交 {total} 个任务，{passed} 个被接收并正确完成，{refused} 个在过载时被拒绝。MCP 官方客户端通过全部 5 个工具的联调。",
        "",
        "原始记录  " + " · ".join(f"[{k}]({selected[k][0].name})" for k in STAGES),
        "",
        "## 故障恢复",
        "",
        "|故障点|实测|恢复依据|",
        "|---|---:|---|",
        f"|Runtime 非正常退出|3/3|新进程接管相同容器和内核代次，读回 173。终止至重新读回中位数 {median(r['runtime']['ready_and_read_ms'] for r in a['rounds']) / 1000:.2f} 秒|",
        "|Worker 在首步检查点保存后退出|3/3|沿用干净会话，未重放|",
        "|第二步已执行、未保存检查点即退出|3/3|原会话读到未提交标记，接管时新建会话并重放已提交的首步|",
        f"|Worker 退出后内核也崩溃|3/3|内核代次递增，旧变量消失，新计算得到 42。内核故障至探针完成中位数 {median(i['kernel']['recovered_ms'] for i in w if i['kernel']) / 1000:.2f} 秒，随后接管并重放|",
        "",
        f"每个任务并发提交 8 次同一幂等键。共 {sum(i['submissions'] for i in w)} 次提交只生成 {len(w)} 个任务。9 次终态重投均被忽略，旧 Worker 的 {sum(i['stale_operations_rejected'] for i in w)} 次过期写入均被拒绝。每次都验证了 SSE 游标续读、单次 done、空待确认队列和检查点删除。",
        "",
        f"从观察到 Worker 退出至新进程取得待确认条目的中位时间为 {times('claim_ms') / 1000:.2f} 秒，至接管进程完成并退出为 {times('worker_exit_to_result_check_ms') / 1000:.2f} 秒。两项均包含检查和进程开销。测试租约为 1.8 秒，计时起点和最后续租时刻不同。每轮核验 3 种 Worker 故障。固定脚本驱动真实 Python 执行。",
        "",
        "队列按至少一次投递，终态提交有所有权校验。未提交代码可能在不同沙箱执行两次，无法据此保证外部副作用只发生一次。测试主动关闭被替换的旧会话，未测其自然过期时间。",
        "",
        "## 轻量压测",
        "",
        f"建会话每组排除 1 次预热后各测 {cold['n']} 次。冷启动 P50 / P95 为 {cold['p50_ms']:.1f} / {cold['p95_ms']:.1f} 毫秒，预热池命中为 {warm['p50_ms']:.1f} / {warm['p95_ms']:.1f} 毫秒。预热池目标 1 个，测量前等待补满。这里只计建会话的请求时间，排除了补充和销毁时间。",
        "",
        "|并发|提交|成功|容量拒绝|成功 P50 / P95（秒）|排队 P95（秒）|合并吞吐（次/秒）|三轮吞吐中位数|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, x in zip(trials, metrics, strict=True):
        lines.append(
            f"|{case['concurrency']}|{x['n']}|{x['success']}|{x['capacity_rejected']}|{x['p50_ms'] / 1000:.2f} / {x['p95_ms'] / 1000:.2f}|{x['queue_p95_ms'] / 1000:.2f}|{x['successful_per_second']:.3f}|{case['median']['successful_per_second']:.3f}|"
        )
    lines += [
        "",
        f"每档先热身 1 次，再做 3 轮突发请求。2 个 Worker，队列容量 4，包含正在处理的任务。关闭客户端 429 重试，8 并发的拒绝 P95 为 {metrics[-1]['reject_p95_ms']:.1f} 毫秒。只对成功样本合并计算最近秩延迟分位数，合并吞吐为成功数除以三轮耗时之和。过载时只计成功请求的延迟，不能代表全部请求。",
        "",
        "端到端计时从 POST 提交到读完 SSE 并核对 GET 终态。每个接收任务在冷沙箱执行固定的 print(6*7)，检查真实 stdout、回答和唯一终态。未测模型推理、持续吞吐或生产饱和点。",
        "",
        f"只采集专用沙箱。内存 usage 有 {mem['n']} 个样本，观测最大值 {mem['maximum']} MiB。相邻两次都存在的沙箱按 CPU 时间差估算，共 {cpu['n']} 个有效样本，合计观测最大值 {cpu['maximum']}%（100% 为一核）。快照可能漏过短峰值，不含宿主、Redis 和 Worker。",
        "",
        "## MCP 客户端",
        "",
        f"官方 Python SDK {m['mcp_version']}，ClientSession → stdio → FastMCP，协商协议版本 {m['protocol_version']}。发现 5 个工具，正常调用 7 次。上传 CSV 后分两次执行，跨调用保留变量，{m['row_count']} 行求和得到 {m['total']}，重新下载输入和输出并逐字节核对。额外两次负向调用均按预期被拒绝。关闭后直接查询会话得到 HTTP 404。",
        "",
        f"本机 {env['os']}，Python {env['python']}，Docker {env['docker']}，Redis {selected['recovery'][1]['redis_version']}。仅用回环临时端口和专用测试租户，未创建密钥，未覆盖正式鉴权。每项结束后都按本轮标签复核，无残留容器或卷。详见[复现方法](../../docs/local_acceptance.md)。",
        "",
    ]
    return "\n".join(lines)
