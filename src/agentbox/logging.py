import json
import logging
from typing import Any


def event(
    name: str,
    *,
    session_id: str | None = None,
    task_id: str | None = None,
    trace_id: str | None = None,
    **data: Any,
) -> None:
    logging.getLogger("agentbox").info(
        json.dumps(
            dict(event=name, session_id=session_id, task_id=task_id, trace_id=trace_id, **data),
            ensure_ascii=False,
            default=str,
        )
    )
