"""Offline by default. Explicitly run a dedicated, self-cleaning local acceptance suite."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from verify_local import LABEL, REDIS, ROOT, SANDBOX, child_env, cleanup, inspect_local, start_redis

sys.path.insert(0, str(ROOT))
from accept_process import config
from redis.asyncio import Redis

from agentbox.eval.runner import publish
from agentbox.queue.streams import GROUP, Delivery, LostLease, TaskQueue
from agentbox.runtime.docker_client import local_endpoint
from agentbox.sdk.client import AsyncAgentBox
from bench.envinfo import git_sha, local_port


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def ms(start):
    return round((time.monotonic() - start) * 1000, 2)


def write(path, body):
    publish(path, json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def new_client(url):
    local_port(url)
    return AsyncAgentBox(url, retry_429=False, timeout=95)


class Lab:
    def __init__(self, stage, tag, images, url, log):
        self.stage = stage
        self.log = log
        self.env = child_env(tag, images[SANDBOX], url)
        self.env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
        self.cfg = config(tag, url, stage, False)
        self.db = Redis.from_url(url, decode_responses=True)
        self.q = TaskQueue(self.cfg, self.db)
        self.processes = []
        self.runtime = None
        self.url = ""

    async def child(self, role, **kwargs):
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            str(ROOT / "scripts" / "accept_process.py"),
            cwd=ROOT,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.processes.append(proc)
        proc.stdin.write(
            (json.dumps(dict(stage=self.stage, role=role, base=self.url, **kwargs)) + "\n").encode()
        )
        await proc.stdin.drain()
        return proc

    async def ready(self, proc):
        async with asyncio.timeout(70):
            while True:
                line = await proc.stdout.readline()
                require(bool(line), "Child stopped during startup. See the dedicated stderr log.")
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict) and ("url" in msg or msg.get("ready")):
                    return msg

    async def start(self, pooled=False):
        self.runtime = await self.child("runtime", pooled=pooled)
        self.url = (await self.ready(self.runtime))["url"]
        async with self.client() as client:
            response = await client.http.get("/readyz")
            require(response.status_code == 200, "Runtime not ready")

    def client(self):
        return new_client(self.url)

    async def stop(self, proc, *, force=False):
        if proc.returncode is None and not force and proc == self.runtime:
            proc.stdin.close()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), 55)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await asyncio.wait_for(proc.wait(), 20)
        if proc.stdin and not proc.stdin.is_closing():
            proc.stdin.close()
        if proc == self.runtime and not force:
            require(proc.returncode == 0, "Runtime failed during shutdown")

    async def close(self):
        errors = []
        for proc in reversed(self.processes):
            if proc.returncode is None:
                try:
                    await self.stop(proc)
                except Exception as exc:
                    errors.append(type(exc).__name__)
        await self.db.aclose()
        require(not errors, "Dedicated process cleanup incomplete")


async def runtime_fault(lab):
    async with lab.client() as client:
        original = await client.create_session()
        sid = original["session_id"]
        key = lab.q.key("session:" + sid)
        before = await lab.db.hgetall(key)
        require((await client.execute("sentinel = 173"))["status"] == "ok", "initial execution")
        client.session_id = ""  # Drop the HTTP connection only; the new runtime adopts this kernel.
    old = lab.runtime
    start = time.monotonic()
    await lab.stop(old, force=True)
    require(old.returncode != 0, "Fault did not interrupt the dedicated runtime")
    await lab.start()
    async with lab.client() as client:
        attached = await client.attach(sid)
        after = await lab.db.hgetall(key)
        out = await client.execute("print(sentinel)")
        elapsed = ms(start)
        require(
            before["container_id"] == after["container_id"]
            and attached["generation"] == original["generation"]
            and out["stdout"].strip() == "173"
            and out["status"] == "ok",
            "Adoption lost session state",
        )
        return dict(
            old_pid=old.pid,
            new_pid=lab.runtime.pid,
            session=sid,
            container=before["container_id"][:12],
            same_container=True,
            generation=attached["generation"],
            value=173,
            ready_and_read_ms=elapsed,
        )


async def crash_kernel(client):
    start = time.monotonic()
    old = client.generation
    # Fixed code is sent to the dedicated Docker IPython kernel only.
    out = await client.execute("import os\nos._exit(77)", timeout_s=12)
    check = await client.execute("print('acc_value' in globals(), 6 * 7)")
    require(
        out["status"] == "kernel_died"
        and out.get("kernel_restarted")
        and client.generation > old
        and check["status"] == "ok"
        and check["stdout"].strip() == "False 42",
        "Kernel death or lost variables not detected",
    )
    return dict(
        before=old,
        after=client.generation,
        status=out["status"],
        variable_lost=True,
        probe=42,
        recovered_ms=ms(start),
    )


async def terminal_replay(q, old, client):
    await q.redis.xadd(old.stream, {"task_id": old.tid})
    require(await q.receive("duplicate", block_ms=0) is None, "Terminal task re-executed")
    pending = await q.redis.xpending(old.stream, GROUP)
    require(
        pending["pending"] == 0
        and await q.redis.xlen(old.stream) == 0
        and await q.load(old) is None,
        "Unacked entry or leftover checkpoint",
    )
    task = await client.get_task(old.tid)
    events = [x async for x in client.stream_task_events(old.tid)]
    names = [e["event"] for e in events]
    require(
        task["status"] == "succeeded"
        and task["attempts"] == 2
        and task["result"]["answer"] == "@answer[42]"
        and task["result"]["scripted"]
        and "stdout: 42 1" in task["result"]["trace"][1]["observation"]
        and names.count("running") == 2
        and names.count("done") == 1
        and names[-1] == "done",
        "Unexpected trace, answer, attempts or terminal event count",
    )
    suffix = [e async for e in client.stream_task_events(old.tid, events[1]["id"])]
    require(suffix == events[2:], "SSE cursor replay mismatch")
    return names


async def worker_fault(lab, fault):
    q = lab.q
    stream = q.stream("interactive")
    async with lab.client() as client:
        idem = uuid4().hex
        jobs = await asyncio.gather(
            *(
                client.submit_task(
                    {"question": "Compute 40 plus 2", "format": "@answer[number]"},
                    idempotency_key=idem,
                )
                for _ in range(8)
            )
        )
        tid = jobs[0]["task_id"]
        require(
            all(j["task_id"] == tid for j in jobs)
            and sum(not j["deduplicated"] for j in jobs) == 1
            and await lab.db.xlen(stream) == 1,
            "Idempotent submission mismatch",
        )
        victim = await lab.child("victim", tid=tid, fault=fault)
        rc = await asyncio.wait_for(victim.wait(), 110)
        require(rc == (74 if fault == "dirty" else 73), f"Victim missed fault boundary, exit {rc}")
        start = time.monotonic()
        pending = await lab.db.xpending_range(stream, GROUP, "-", "+", 2)
        require(len(pending) == 1 and pending[0]["consumer"] == "victim", "No pending delivery")
        old = Delivery(tid, stream, pending[0]["message_id"], "victim", 1, {})
        cp = await q.load(old)
        require(
            cp and cp.dirty == (fault == "dirty") and cp.state.get("steps") == 1,
            "Checkpoint boundary mismatch",
        )
        async with lab.client() as probe:
            await probe.attach(cp.session_id)
            out = await probe.execute("print(acc_value, globals().get('acc_seen', 0))")
            require(
                out["stdout"].strip() == ("40 1" if fault == "dirty" else "40 0"),
                "Wrong cell boundary",
            )
            kernel = await crash_kernel(probe) if fault == "kernel" else None
            probe.session_id = ""
        successor = await lab.child("successor", tid=tid)
        async with asyncio.timeout(40):
            while not (raw := await lab.db.get(q.key("acquired:" + tid))):
                require(successor.returncode is None, "Successor failed to claim")
                await asyncio.sleep(0.05)
        claimed = ms(start)
        require(json.loads(raw) == [old.entry, 2], "Expected a claim of the same pending entry")
        fenced = 0
        for op in [lambda: q.save(old, cp), lambda: q.emit(old, "old", {})]:
            try:
                await op()
            except LostLease:
                fenced += 1
        require(
            fenced == 2 and not await q.finish(old, {"status": "failed"}), "Stale worker not fenced"
        )
        await lab.db.set(q.key("go:" + tid), "1")
        require(await asyncio.wait_for(successor.wait(), 115) == 0, "Successor failed")
        completed = ms(start)
        events = await terminal_replay(q, old, client)
        replayed = events.count("replayed")
        require(replayed == int(fault != "clean"), "Unexpected restore path")
        if fault == "dirty":
            async with lab.client() as original:
                await original.attach(cp.session_id)
        return dict(
            fault=fault,
            task_id=tid,
            entry=old.entry,
            attempts=2,
            dirty=cp.dirty,
            victim_pid=victim.pid,
            exit=rc,
            successor_pid=successor.pid,
            submissions=8,
            distinct_tasks=1,
            stale_operations_rejected=3,
            replay_events=replayed,
            duplicate_ignored=True,
            done=events.count("done"),
            pending_after=0,
            sse_resume=True,
            answer=42,
            observed_cell="42 1",
            events=events,
            claim_ms=claimed,
            worker_exit_to_result_check_ms=completed,
            kernel=kernel,
        )


def source_hash():
    files = [f for sub in ["src/agentbox", "bench", "scripts"] for f in (ROOT / sub).rglob("*.py")]
    return hashlib.sha256(
        b"".join(
            f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes() for f in sorted(files)
        )
    ).hexdigest()


async def recovery(lab, save):
    async with lab.client() as c:
        await c.create_session()
        require((await c.execute("print(42)"))["stdout"].strip() == "42", "Warm-up failed")
    rounds = []
    for i in range(3):
        row = {"runtime": await runtime_fault(lab), "workers": []}
        for fault in ("clean", "dirty", "kernel"):
            sample = await worker_fault(lab, fault)
            row["workers"].append(sample)
            save(dict(rounds=[*rounds, row]))
            print("verified", i + 1, fault, flush=True)
        rounds.append(row)
    samples = [item for r in rounds for item in r["workers"]]
    return dict(
        passed=True,
        rounds=rounds,
        summary=dict(
            runtime_recovered=len(rounds),
            worker_recovered=len(samples),
            uncommitted_recovered=sum(i["dirty"] for i in samples),
            kernel_recovered=sum(i["kernel"] is not None for i in samples),
            duplicate_deliveries_ignored=sum(i["duplicate_ignored"] for i in samples),
            submissions=sum(i["submissions"] for i in samples),
            terminal_events=sum(i["done"] for i in samples),
            stale_rejections=sum(i["stale_operations_rejected"] for i in samples),
            runtime_median_ms=statistics.median(i["runtime"]["ready_and_read_ms"] for i in rounds),
            exit_to_claim_median_ms=statistics.median(i["claim_ms"] for i in samples),
            kernel_median_ms=statistics.median(
                i["kernel"]["recovered_ms"] for i in samples if i["kernel"]
            ),
            exit_to_completion_median_ms=statistics.median(
                i["worker_exit_to_result_check_ms"] for i in samples
            ),
        ),
    )


def sample_sandboxes(engine, tag):
    stats = {}
    labels = [f"{LABEL}={tag}", "agentbox.managed=true", "agentbox.template=python-ds"]
    for c in engine.containers.list(filters={"label": labels}):
        if c.labels.get(LABEL) != tag or c.labels.get("agentbox.namespace") != "trial_" + tag:
            continue
        try:
            raw = c.stats(stream=False, one_shot=True)
            cpu = raw["cpu_stats"]["cpu_usage"]["total_usage"]
            memory = raw["memory_stats"]["usage"]
            stats[c.id] = (time.monotonic(), cpu, memory)
        except (KeyError, TypeError):
            continue
        except Exception as exc:
            if getattr(exc, "status_code", 0) not in (404, 409):
                raise
    return stats


async def resources(engine, tag, samples, stop):
    last = {}
    begin = time.monotonic()
    while not stop.is_set():
        now = await asyncio.to_thread(sample_sandboxes, engine, tag)
        cpu = []
        for cid, (current, usage, _) in now.items():
            if cid in last and usage >= last[cid][1] and current > last[cid][0]:
                cpu.append(100 * (usage - last[cid][1]) / 1e9 / (current - last[cid][0]))
        samples.append(
            dict(
                at_ms=ms(begin),
                sampled_containers=len(now),
                memory_mib=round(sum(x[2] for x in now.values()) / 1048576, 2) if now else None,
                cpu_percent=round(sum(cpu), 2) if cpu else None,
                matched_cpu=len(cpu),
            )
        )
        last = now
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), 0.6)


async def light(lab, engine, tag, save):
    from bench.light import measure_light

    workers = [await lab.child("load", name="bench_" + str(i)) for i in (1, 2)]
    for child in workers:
        await lab.ready(child)
    samples = []
    stop = asyncio.Event()
    monitor = asyncio.create_task(resources(engine, tag, samples, stop))
    try:
        cold = await measure_light(lab.client, pooled=False)
        save(dict(cold=cold))
        print("cold and queue bursts", cold["passed"], flush=True)
        for child in workers:
            require(child.returncode is None, "Worker lost during load")
            await lab.stop(child, force=True)
        require(await lab.db.xlen(lab.q.stream("interactive")) == 0, "Leftover queue entries")
        await lab.stop(lab.runtime)
        await lab.start(pooled=True)

        async def warm():
            async with asyncio.timeout(50), lab.client() as c:
                while True:
                    resp = await c.http.get("/metrics")
                    resp.raise_for_status()
                    if any(
                        float(line.split()[-1]) >= 1
                        for line in resp.text.splitlines()
                        if line.startswith("agentbox_pool_ready{")
                    ):
                        return
                    await asyncio.sleep(0.1)

        pooled = await measure_light(lab.client, pooled=True, before_acquire=warm)
    finally:
        stop.set()
        await monitor
    summary = {}
    for key in ("memory_mib", "cpu_percent"):
        values = [r[key] for r in samples if r[key] is not None]
        summary[key] = dict(
            n=len(values),
            maximum=max(values, default=None),
            mean=round(statistics.mean(values), 2) if values else None,
        )
    return dict(
        passed=bool(cold["passed"] and pooled["passed"]),
        cold=cold,
        pooled=pooled,
        resources=dict(
            scope="selected test sandboxes only; 100% = one CPU; snapshot RSS+cache/usage",
            summary=summary,
            samples=samples,
        ),
    )


async def execute(lab, engine, tag, save, extra_site):
    try:
        await lab.q.start()
        await lab.start()
        if lab.stage == "recovery":
            return await recovery(lab, save)
        if lab.stage == "light":
            return await light(lab, engine, tag, save)
        from mcp_acceptance import run_acceptance

        result = await run_acceptance(lab.url, extra_site=extra_site)
        return dict(passed=result["status"] == "passed", **result)
    finally:
        await lab.close()


def run(stage, extra_site=None):
    import docker

    require("AGENTBOX_API_KEY" not in os.environ, "Use a test process without an API key")
    tag = uuid4().hex
    directory = ROOT / "results/bench"
    directory.mkdir(parents=True, exist_ok=True)
    key = stage + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / (key + ".json")
    print("evidence", path.name, flush=True)
    engine = docker.DockerClient(base_url=local_endpoint(), timeout=25)
    record = dict(
        stage=stage,
        started=datetime.now(timezone.utc).isoformat(),
        passed=False,
        cleanup="pending",
        mode="local_separate_processes_test_tenant",
        llm_calls=0,
        source_sha256=source_hash(),
        git_sha=git_sha(),
    )

    def save(partial):
        record["data"] = partial
        write(path, record)

    try:
        images = inspect_local(engine)
        require(images[REDIS] and images[SANDBOX], "Both local images must already exist")
        record["images"] = {name: images[name] for name in (REDIS, SANDBOX)}
        info = engine.info()
        record["environment"] = dict(
            os=platform.platform(),
            python=platform.python_version(),
            docker=engine.version()["Version"],
            engine_cpus=info.get("NCPU"),
            engine_mem_bytes=info.get("MemTotal"),
            cpu=platform.processor(),
        )
        url, record["redis_version"] = start_redis(engine, images[REDIS], tag)
        with (directory / (key + ".log")).open("xb") as log:
            lab = Lab(stage, tag, images, url, log)
            record["config"] = lab.cfg.model_dump(
                include={
                    "claim_idle_ms",
                    "pool_max_total",
                    "create_concurrency",
                    "max_queue_depth",
                    "sandbox_cpus",
                    "sandbox_pids_limit",
                    "sandbox_mem_mb",
                    "sandbox_disk_mb",
                    "release_policy",
                    "admission_enabled",
                }
            )
            record["data"] = asyncio.run(execute(lab, engine, tag, save, extra_site))
            require(record["data"]["passed"], "One or more checks failed")
        record["passed"] = True
    except BaseException as exc:
        record["error"] = type(exc).__name__
        record["failure_site"] = [
            f"{Path(t.filename).name}:{t.lineno} {t.name}"
            for t in traceback.extract_tb(exc.__traceback__)[-6:]
        ]
        raise
    finally:
        try:
            cleanup(engine, tag)
            remaining = engine.containers.list(all=True, filters={"label": f"{LABEL}={tag}"})
            volumes = engine.volumes.list(filters={"label": f"agentbox.namespace=trial_{tag}"})
            record["remaining"] = dict(containers=len(remaining), volumes=len(volumes))
            require(not remaining and not volumes, "Check dedicated test resources")
            record["cleanup"] = "completed"
        except BaseException:
            record["passed"] = False
            record["cleanup"] = "inspect"
            record["run_tag"] = tag
            raise
        finally:
            record["ended"] = datetime.now(timezone.utc).isoformat()
            write(path, record)
            engine.close()
    print(stage, "passed", path.name, "cleanup", record["cleanup"], flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["recovery", "light", "mcp"])
    parser.add_argument("--run-local", action="store_true")
    parser.add_argument("--mcp-site")
    args = parser.parse_args()
    if args.run_local:
        run(args.stage, args.mcp_site)
    else:
        print("Plan only", args.stage, "local image requirements", REDIS, SANDBOX)
