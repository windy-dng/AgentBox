"""One JSON line per command or event. This process runs *inside* the sandbox."""

from __future__ import annotations

import base64
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from queue import Empty
from typing import Any
from uuid import uuid4

from jupyter_client import BlockingKernelClient

RUN = Path("/run/agentbox")
CAP = int(os.getenv("OUTPUT_CAP_BYTES", "1048576"))
GRACE = float(os.getenv("INTERRUPT_GRACE_S", "3"))
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
INSPECT = r"""
def _agentbox_inspect():
    import json, types
    ns = {}
    for key, value in list(globals().items()):
        if not key.isidentifier() or key.startswith('_') or key in {'In','Out','exit','quit','get_ipython','open'} or isinstance(value, types.ModuleType):
            continue
        item = {'type':type(value).__name__}
        if item['type'] == 'DataFrame':
            item.update(shape=list(value.shape), columns=[str(x)[:80] for x in value.columns[:50]], dtypes=[str(x) for x in value.dtypes[:50]])
        elif item['type']=='ndarray':
            item.update(shape=list(value.shape),dtype=str(value.dtype))
        elif isinstance(value,(bool,int,float,str)):
            item['repr']=repr(value)[:150]
        ns[key]=item
        if len(ns)>=100: break
    print(json.dumps(ns,ensure_ascii=True))
_agentbox_inspect()
del _agentbox_inspect
"""


def generation() -> int:
    try:
        return int((RUN / "generation").read_text())
    except (OSError, ValueError):
        return 0


def signal_kernel(sig: int) -> None:
    pid = int((RUN / "kernel.pid").read_text())
    if pid <= 1:
        raise ValueError("bad pid")
    os.kill(pid, sig)


class Bridge:
    def __init__(self) -> None:
        self.gen = 0
        self.client: BlockingKernelClient | None = None

    def connect(self, different: int | None = None) -> None:
        current = generation()
        if (
            self.client
            and current == self.gen
            and current != different
            and (RUN / "kernel.pid").exists()
        ):
            return
        self.close()
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            current = generation()
            if current and current != different and (RUN / "kernel.pid").exists():
                client = BlockingKernelClient(connection_file=str(RUN / "kernel.json"))
                try:
                    client.load_connection_file()
                    client.start_channels()
                    client.wait_for_ready(timeout=4)
                except Exception:
                    client.stop_channels()
                else:
                    self.gen = current
                    self.client = client
                    return
            time.sleep(0.1)
        raise TimeoutError("kernel not ready")

    def close(self) -> None:
        if self.client:
            self.client.stop_channels()
            self.client = None

    def request(self, msg: dict[str, Any]) -> None:
        rid = msg["id"]
        started = time.monotonic()

        def send(kind: str, **kwargs: Any) -> None:
            print(json.dumps(dict(id=rid, type=kind, **kwargs), ensure_ascii=True), flush=True)

        status = "ok"
        count = None
        truncated = False
        attrs: dict[str, Any] = {}
        try:
            self.connect()
            op = msg["op"]
            if op == "restart":
                signal_kernel(signal.SIGKILL)
                self.connect(self.gen)
            elif op == "interrupt":
                signal_kernel(signal.SIGINT)
            elif op == "ping":
                attrs["ready"] = True
            elif op in ("execute", "inspect_vars"):
                inspect = op == "inspect_vars"
                assert self.client
                mid = self.client.execute(
                    INSPECT if inspect else msg["code"],
                    store_history=not inspect,
                    allow_stdin=False,
                )
                remaining = CAP
                inspecting = []
                deadline = started + float(msg.get("timeout_s", 5))
                while True:
                    if generation() != self.gen or not (RUN / "kernel.pid").exists():
                        status = "kernel_died"
                        self.close()
                        break
                    if time.monotonic() >= deadline:
                        if status != "timeout":
                            signal_kernel(signal.SIGINT)
                            status = "timeout"
                            deadline = time.monotonic() + GRACE
                        else:
                            signal_kernel(signal.SIGKILL)
                            status = "kernel_died"
                            self.close()
                            break
                    try:
                        event = self.client.get_iopub_msg(timeout=0.1)
                    except Empty:
                        continue
                    if event.get("parent_header", {}).get("msg_id") != mid:
                        continue
                    body = event["content"]
                    typ = event["msg_type"]
                    if typ == "status" and body.get("execution_state") == "idle":
                        break
                    if typ == "execute_input":
                        count = body["execution_count"]
                    elif typ == "error":
                        if status != "timeout":
                            status = (
                                "interrupted" if body["ename"] == "KeyboardInterrupt" else "error"
                            )
                        send(
                            "error",
                            ename=body["ename"][:256],
                            evalue=ANSI.sub("", body["evalue"])[:4096],
                            traceback=[ANSI.sub("", x)[:4096] for x in body["traceback"][-12:]],
                        )
                    elif typ in ("stream", "execute_result", "display_data"):
                        data = body.get("data", {})
                        plot = data.get("application/vnd.agentbox.plot+json")
                        if plot and not inspect:
                            send("display", mime="image/png", path=plot["path"])
                            continue
                        if "image/png" in data and not inspect:
                            dest = Path("/workspace/outputs") / ("fig_" + uuid4().hex + ".png")
                            with dest.open("xb") as handle:
                                handle.write(base64.b64decode(data["image/png"], validate=True))
                            send("display", mime="image/png", path=str(dest))
                            continue
                        raw = body.get("text", data.get("text/plain", "")).encode("utf-8")
                        if len(raw) > remaining:
                            truncated = True
                        text = raw[:remaining].decode("utf-8", errors="ignore")
                        remaining = max(0, remaining - len(raw))
                        if not text:
                            continue
                        if inspect:
                            inspecting.append(text)
                        elif typ == "stream":
                            send("stream", name=body["name"], text=text)
                        else:
                            send("result", text=text)
                if inspect and status == "ok":
                    attrs["variables"] = json.loads("".join(inspecting))
                # Consume the matching shell reply as well as iopub to avoid queue growth.
                if self.client:
                    until = time.monotonic() + 1
                    while time.monotonic() < until:
                        try:
                            if (
                                self.client.get_shell_msg(timeout=0.1)
                                .get("parent_header", {})
                                .get("msg_id")
                                == mid
                            ):
                                break
                        except Empty:
                            continue
            else:
                raise ValueError("unknown operation")
        except Exception as exc:
            self.close()
            if status == "ok":
                status = "error"
            send("error", ename=type(exc).__name__, evalue=str(exc)[:1024], traceback=[])
        send(
            "done",
            status=status,
            execution_count=count,
            duration_ms=round((time.monotonic() - started) * 1000, 2),
            truncated=truncated,
            generation=self.gen,
            **attrs,
        )


def main() -> None:
    if os.getuid() != 1000:
        raise RuntimeError("sandbox user required")
    if "--interrupt" in sys.argv:
        signal_kernel(signal.SIGINT)
        return
    bridge = Bridge()
    try:
        for line in sys.stdin:
            bridge.request(json.loads(line))
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
