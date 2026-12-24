import json
from typing import Any, AsyncIterator

from starlette.responses import Response, StreamingResponse

from agentbox.errors import BoxError


async def aggregate(events: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "stdout": "",
        "stderr": "",
        "outputs": [],
        "result": None,
        "error": None,
        "truncated": False,
    }
    async for e in events:
        match e["type"]:
            case "stream":
                if e["name"] in ("stderr", "stdout"):
                    out[e["name"]] += e["text"]
            case "display":
                out["outputs"].append({"type": e["mime"], "path": e["path"]})
            case "result":
                out["result"] = e["text"]
            case "error":
                out["error"] = {k: e[k] for k in ("ename", "evalue", "traceback") if k in e}
            case "done":
                out.update({k: v for k, v in e.items() if k not in ("type", "id")})
            case "kernel_restarted":
                out["kernel_restarted"] = True
    if "status" not in out:
        raise BoxError("INTERNAL", "Missing final event", 502)
    return out


def sse(events: AsyncIterator[tuple[str, str, dict[str, Any]]]) -> Response:
    async def encode() -> AsyncIterator[dict[str, str]]:
        async for seq, kind, data in events:
            yield {
                "event": kind,
                "data": json.dumps(data, ensure_ascii=False, allow_nan=False),
                **({"id": seq} if seq else {}),
            }

    try:
        from sse_starlette.sse import EventSourceResponse
    except ImportError:

        async def plain() -> AsyncIterator[str]:
            async for item in encode():
                yield "".join(f"{k}: {v}\n" for k, v in item.items()) + "\n"

        return StreamingResponse(
            plain(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return EventSourceResponse(encode(), ping=15)
