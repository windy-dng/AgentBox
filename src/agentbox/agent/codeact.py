"""CodeAct orchestration. No host-side code execution or implicit data upload."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from pydantic import BaseModel, Field

from agentbox.config import Settings
from agentbox.observability import metrics

from .answer import validated_answer
from .column_hints import column_hint
from .context import ContextStrategy, fingerprint, observation, truncate, variables_delta
from .execution_evidence import capture, compare, field_digest, has_field_contract, replay_digest
from .group_sums import GroupSumCheck, reference
from .llm_client import LLMClient, LLMResponse
from .prompts import (
    EVIDENCE_CORRECTIONS,
    EXECUTE_TOOL,
    GROUP_KEYS,
    GROUP_ROLES,
    PROMPT_VERSION,
    RELOAD_GROUP_INPUT,
    RETRY_BLOCKED,
    preview_code,
    system_prompt,
    user_message,
)
from .retry_guard import Risk, inspect_retry
from .review import guidance, issue

EventHandler = Callable[[str, dict], Awaitable[None]]
Checkpoint = Callable[[dict], Awaitable[None]]
FENCE = re.compile(r"^\x60{3}(?:python|py)[ \t]*\r?\n(.*?)^\x60{3}[ \t]*\r?$", re.M | re.S | re.I)
CODE_LIMIT = 64 * 1024


class Session(Protocol):
    session_id: str
    generation: int

    async def execute(self, code: str, timeout_s: float | None = None) -> dict: ...
    async def inspect_vars(self) -> dict: ...


class State(BaseModel):
    prompt_version: str = PROMPT_VERSION
    session_id: str
    generation: int
    messages: list[dict] = Field(default_factory=list)
    codes: list[str] = Field(default_factory=list)
    code_statuses: list[str] = Field(default_factory=list)
    replay_digests: list[str] = Field(default_factory=list)
    var_summaries: dict = Field(default_factory=dict)
    steps: int = 0
    usage: dict[str, int] = Field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0}
    )
    usage_complete: bool = True
    charged: int = 0
    trace: list[dict] = Field(default_factory=list)
    outputs: list[dict] = Field(default_factory=list)
    correction_used: bool = False
    evidence_correction_used: bool = False
    review_issue: str | None = None
    column_helper_ready: bool = False
    retry_guard: bool = True
    retry_watch: list[Risk] = Field(default_factory=list)
    retry_aliases: dict[str, tuple[str, str]] = Field(default_factory=dict)
    retry_pending: bool = False
    final: dict | None = None


def parse_action(response: LLMResponse, mode: str) -> tuple[str | None, str]:
    """Return either (cell, '') or (None, answer). A single cell ensures one observation per turn."""
    text = response.content.strip()
    if mode == "tools":
        if not response.tool_calls:
            return None, text
        if len(response.tool_calls) != 1:
            raise ValueError("Expected one function call")
        tool = response.tool_calls[0]
        fn = tool.get("function")
        if (
            not tool.get("id")
            or tool.get("type", "function") != "function"
            or not isinstance(fn, dict)
            or fn.get("name") != "execute_python"
        ):
            raise ValueError("Only execute_python is available")
        raw = fn.get("arguments")
        if not isinstance(raw, str):
            raise ValueError("Expected JSON arguments")
        args = json.loads(raw)
        if not isinstance(args, dict) or set(args) != {"code"}:
            raise ValueError("Expected exactly one code argument")
        code = args["code"]
    else:
        if (
            text.startswith("FINAL ANSWER:")
            and not response.tool_calls
            and "\x60\x60\x60" not in text
        ):
            return None, text[len("FINAL ANSWER:") :].strip()
        blocks = FENCE.findall(text)
        if (
            len(blocks) != 1
            or response.tool_calls
            or "FINAL ANSWER:" in text
            or text.count("\x60\x60\x60") != 2
        ):
            raise ValueError("Expected one fenced Python block or FINAL ANSWER:")
        code = blocks[0]
    if not isinstance(code, str) or not code.strip() or len(code.encode("utf-8")) > CODE_LIMIT:
        raise ValueError("Invalid code argument")
    return code, ""


def _meter(state: State, response: LLMResponse, model: str) -> None:
    counts = response.usage
    complete = all(k in counts and counts[k] >= 0 for k in state.usage)
    state.usage_complete &= complete
    for role in ("prompt", "completion"):
        key = role + "_tokens"
        value = max(0, counts.get(key, 0))
        state.usage[key] += value
        metrics.llm_tokens_total.labels(direction=role).inc(value)
    metrics.llm_latency_seconds.labels(model=model).observe(response.latency_ms / 1000)
    # Missing provider data is never reported as actual usage. Bound further work by a byte proxy.
    state.charged += (
        sum(max(0, counts[k]) for k in state.usage)
        if complete
        else (
            len(json.dumps(state.messages, ensure_ascii=False).encode())
            + len(response.model_dump_json().encode())
        )
    )


class CodeAct:
    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm

    async def run(
        self,
        session: Session,
        payload: dict,
        *,
        emit: EventHandler | None = None,
        checkpoint: Checkpoint | None = None,
        resume: dict | None = None,
        inputs: dict[str, bytes] | None = None,
    ) -> dict:
        s = self.settings
        mode = s.agent_mode
        strategy = ContextStrategy(payload.get("context_strategy") or s.context_strategy)
        feedback = payload.get("error_feedback")
        if feedback is None:
            feedback = s.error_feedback
        max_steps = min(s.max_steps, int(payload.get("max_steps") or s.max_steps))
        fmt = str(payload.get("format") or "")
        files = payload.get("files") or []
        matching = payload.get("column_matching", True)
        guard = payload.get("retry_guard", True)
        if type(matching) is not bool or type(guard) is not bool:
            raise ValueError("column_matching and retry_guard must be booleans")
        column_matching = bool(files) and matching
        require_evidence = bool(payload.get("require_evidence"))
        expected = None
        if payload.get("group_sum_check") is not None:
            check = GroupSumCheck.model_validate(payload["group_sum_check"])
            check.validate_contract(files, fmt)
            if not inputs or list(inputs) != files:
                raise ValueError("group_sum_check requires the original CSV bytes")
            expected = await asyncio.to_thread(
                reference, check, inputs[files[0]], column_matching=matching
            )
            require_evidence = True
        if require_evidence and not has_field_contract(fmt):
            raise ValueError("require_evidence requires unique @field[...] names in format")
        signal = str(getattr(self.llm, "model", "unknown"))
        state = (
            State.model_validate(resume)
            if resume
            else State(
                session_id=session.session_id, generation=session.generation, retry_guard=guard
            )
        )
        if state.final is not None:
            return state.final
        if state.prompt_version != PROMPT_VERSION:
            raise ValueError("Cannot resume a different prompt version")
        if state.messages and (
            state.column_helper_ready != column_matching or state.retry_guard != guard
        ):
            raise ValueError("Cannot change column matching or retry guard during recovery")
        state.session_id = session.session_id
        state.generation = session.generation

        async def event(kind: str, data: dict) -> None:
            if emit:
                await emit(kind, data)

        async def save() -> None:
            if checkpoint:
                await checkpoint(state.model_dump(mode="json"))

        async def finish(
            error: str | None,
            answer: str = "",
            fields: dict | None = None,
            *,
            evidence_step: int | None = None,
        ) -> dict:
            verification = "format_checked_only" if fields else "unverified"
            if evidence_step is not None:
                verification = "group_sum_matched" if expected else "execution_matched"
            result = {
                "status": "failed" if error else "succeeded",
                "answer": answer,
                "answers": fields or {},
                "error": error,
                "usage": state.usage,
                "usage_complete": state.usage_complete,
                "prompt_version": PROMPT_VERSION,
                "trace": state.trace,
                "steps": state.steps,
                "outputs": state.outputs,
                "format_corrections": int(state.correction_used),
                "evidence_corrections": int(state.evidence_correction_used),
                "evidence_step": evidence_step,
                "execution_errors": sum(
                    a in {"error", "timeout", "kernel_died", "interrupted"}
                    for a in state.code_statuses
                ),
                "timeouts": state.code_statuses.count("timeout"),
                "kernel_restarts": sum(o.get("restarted", False) for o in state.trace),
                "model": signal,
                "verification": verification,
                "column_helper_ready": state.column_helper_ready,
                "retry_guard": state.retry_guard,
                "retry_block_count": sum(t.get("status") == "retry_blocked" for t in state.trace),
            }
            if expected:
                result["group_sum_check"] = {"rows": expected.rows, "groups": expected.groups}
            if payload.get("column_hints"):
                result["column_hint_count"] = sum("column_hint" in turn for turn in state.trace)
            state.final = result
            await save()
            await event(
                "error" if error else "answer",
                {"error": error}
                if error
                else {
                    "answer": answer,
                    "verification": verification,
                    "evidence_step": evidence_step,
                },
            )
            return result

        preview_error = "preview_failed"

        async def execute(cell: str, preview: bool = False) -> tuple[str, bool]:
            nonlocal preview_error
            result = await session.execute(cell, timeout_s=s.default_exec_timeout_s)
            status = result["status"]
            state.codes.append(cell)
            state.code_statuses.append(status)
            state.replay_digests.append(replay_digest(result))
            generation = int(result.get("generation", state.generation))
            changed = generation != state.generation
            state.generation = generation
            # Stop when local variables may no longer describe the same dataset.
            restarted = changed or status == "kernel_died" or bool(result.get("kernel_restarted"))
            delta = {}
            if (
                not preview
                and not restarted
                and strategy == ContextStrategy.STRUCTURED
                and (status == "ok" or feedback)
            ):
                summary = await session.inspect_vars()
                delta = variables_delta(state.var_summaries, summary)
                state.var_summaries = summary
            view = observation(
                result,
                strategy,
                feedback=feedback,
                head=s.head_chars,
                tail=s.tail_chars,
                delta=delta,
            )
            state.outputs.extend(result.get("outputs") or [])
            rec = {
                "status": status,
                "duration_ms": result.get("duration_ms"),
                "generation": generation,
                "restarted": restarted,
                "truncated": bool(result.get("truncated")),
                "observation": truncate(view, 2000, 1000),
            }
            if (
                payload.get("column_hints")
                and feedback
                and not preview
                and not restarted
                and status == "error"
                and strategy == ContextStrategy.STRUCTURED
            ):
                help_for_key = column_hint(result.get("error"), state.var_summaries)
                if help_for_key:
                    rec["column_hint"], detail = help_for_key
                    view += "\n\n[Column lookup] " + detail
                    rec["observation"] = truncate(view, 2000, 1000)
            error = result.get("error")
            if (
                state.column_helper_ready
                and feedback
                and not restarted
                and status == "error"
                and isinstance(error, dict)
                and error.get("ename") == "KeyError"
            ):
                view += (
                    "\n\n[Column helper] 若是表头查找失败，请用 column_keys(df, key) 查找唯一原始列名。"
                    "如果没有唯一匹配，请查看实际表头，不要重复使用相同的键。"
                )
                rec["observation"] = truncate(view, 2000, 1000)
            if not preview and fmt and status == "ok" and not restarted:
                stdout = str(result.get("stdout") or "")
                problem = issue(cell, stdout)
                if problem:
                    state.review_issue = problem
                    rec["review_issue"] = problem
                elif not result.get("truncated"):
                    try:
                        validated_answer(stdout, fmt)
                    except ValueError:
                        pass
                    else:
                        state.review_issue = None
                hint = ""
                if mode == "codeblock" or state.review_issue:
                    hint = guidance(
                        state.review_issue,
                        stdout if not result.get("truncated") else "",
                        fmt,
                        variables=delta if problem else None,
                    )
                if hint:
                    view += "\n\n[Python output review] " + hint
                    rec["review_hint"] = hint
            if preview:
                state.column_helper_ready = column_matching and status == "ok" and not restarted
                rec["column_helper_ready"] = state.column_helper_ready
                if (
                    column_matching
                    and status == "error"
                    and isinstance(error, dict)
                    and error.get("ename") == "ValueError"
                    and error.get("evalue") == "Duplicate raw column labels"
                ):
                    preview_error = "duplicate_headers"
                    rec["column_issue"] = preview_error
                await event("preview", rec)
            else:
                if fmt and not restarted:
                    rec.update(capture(result, fmt, state.review_issue))
                state.trace[-1].update(rec)
                await event("observation", {"step": state.steps, **rec})
            return view, restarted

        def instructions(*, first: bool = False) -> str:
            base = system_prompt(
                mode,
                bool(fmt),
                first_cell=first,
                require_evidence=require_evidence,
                column_matching=state.column_helper_ready,
                retry_guard=state.retry_guard,
            )
            # A full-table check has an explicit source and unit contract. A generic
            # "reuse the converted values" suggestion can be wrong for that contract.
            if expected:
                base += GROUP_ROLES
                if state.column_helper_ready:
                    base += GROUP_KEYS
            if expected and state.retry_pending:
                return base + RELOAD_GROUP_INPUT
            return base

        if not state.messages:
            preview = ""
            if files:
                try:
                    cell = preview_code(files, column_matching=column_matching)
                except ValueError:
                    return await finish("invalid_file")
                preview, restarted = await execute(cell, True)
                if (
                    state.code_statuses[-1] != "ok"
                    or state.generation != session.generation
                    or restarted
                ):
                    return await finish(preview_error)
            state.messages = [
                {
                    "role": "system",
                    "content": instructions(first=bool(files)),
                },
                {"role": "user", "content": user_message(payload, preview)},
            ]
            await save()

        while state.steps < max_steps:
            if state.charged >= s.token_budget:
                return await finish("token_budget")
            await event("step", {"step": state.steps + 1})
            response = await self.llm.chat(
                state.messages, [EXECUTE_TOOL] if mode == "tools" else None
            )
            _meter(state, response, signal)
            state.steps += 1
            turn: dict[str, Any] = {
                "step": state.steps,
                "usage": response.usage,
                "latency_ms": response.latency_ms,
            }
            state.trace.append(turn)
            if state.charged > s.token_budget:
                turn["status"] = "token_budget"
                return await finish("token_budget")
            try:
                code, answer = parse_action(response, mode)
            except (ValueError, RecursionError):
                turn["status"] = "invalid_action"
                turn["rejected_response"] = truncate(response.content, 700, 300)
                # Reject the ambiguous action; one new response may clarify a prior result.
                if (
                    mode == "codeblock"
                    and fmt
                    and not state.correction_used
                    and not state.review_issue
                    and state.steps < max_steps
                    and len(state.trace) > 1
                    and state.trace[-2].get("status") == "ok"
                ):
                    state.correction_used = True
                    state.messages.append(
                        {
                            "role": "user",
                            "content": "上一条回复无法解析，未执行。请只给一个 Python 代码块，或仅给 FINAL ANSWER: 后接实际计算出的 @字段[值]。",
                        }
                    )
                    await event("format_correction", {"step": state.steps})
                    await save()
                    continue
                return await finish("invalid_action")

            message: dict[str, Any] = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                message["tool_calls"] = response.tool_calls
            state.messages.append(message)
            if code is None:
                if state.retry_pending:
                    turn["status"] = "unresolved_retry"
                    return await finish("unresolved_retry")
                if state.review_issue:
                    turn["status"] = "unresolved_review"
                    return await finish("unresolved_review")
                if (
                    mode == "codeblock"
                    and fmt
                    and payload.get("files")
                    and not any(
                        item.get("code") and item.get("status") == "ok" for item in state.trace
                    )
                ):
                    turn["status"] = "no_successful_execution"
                    return await finish("no_successful_execution")
                try:
                    fields = validated_answer(answer, fmt)
                except ValueError:
                    turn["status"] = "invalid_format"
                    if state.correction_used or state.steps >= max_steps:
                        return await finish("invalid_format")
                    state.correction_used = True
                    complaint = "请更正最终答案格式，保留全部指定字段名，每项写成 @field[value]。"
                    if mode == "codeblock":
                        complaint += "以 FINAL ANSWER: 开头。"
                    state.messages.append({"role": "user", "content": complaint})
                    await event("format_correction", {"step": state.steps})
                    await save()
                    continue
                evidence_step = None
                if fields:
                    verdict, evidence_step = compare(state.trace, fields)
                    # A known mismatch can never be cleared by printing unrelated output.
                    mandatory = (
                        require_evidence
                        or state.evidence_correction_used
                        or (
                            has_field_contract(fmt)
                            and any(t.get("status") == "retry_blocked" for t in state.trace)
                        )
                    )
                    if (
                        expected
                        and verdict == "execution_matched"
                        and field_digest(fields) != expected.digest
                    ):
                        verdict = "group_sum_mismatch"
                    if verdict == "evidence_missing" and not mandatory:
                        verdict = "format_checked_only"
                    if verdict not in ("execution_matched", "format_checked_only"):
                        turn["status"] = verdict
                        if state.evidence_correction_used or state.steps >= max_steps:
                            return await finish(verdict)
                        state.evidence_correction_used = True
                        correction = EVIDENCE_CORRECTIONS[verdict]
                        if verdict == "group_sum_mismatch" and expected:
                            correction += expected.mismatch_hint(fields) + GROUP_ROLES
                            if any(t.get("status") == "retry_blocked" for t in state.trace):
                                correction += RELOAD_GROUP_INPUT
                        state.messages.append({"role": "user", "content": correction})
                        await event("evidence_correction", {"step": state.steps, "reason": verdict})
                        await save()
                        continue
                turn["status"] = "final"
                return await finish(None, answer, fields, evidence_step=evidence_step)

            turn["code"] = code
            signature = fingerprint(code)
            if (
                sum(fingerprint(previous) == signature for previous in state.codes)
                >= s.repeat_limit
            ):
                turn["status"] = "repeat_limit"
                return await finish("repeat_limit")
            review = (
                inspect_retry(code, state.steps, state.retry_watch, state.retry_aliases)
                if guard
                else None
            )
            if review and review.flags:
                # A declined proposal is a model turn, never an execution or replay cell.
                state.retry_pending = True
                turn.update(status="retry_blocked", retry_flags=review.flags)
                await event("retry_blocked", {"step": state.steps, "flags": review.flags})
                hits = sum(t.get("status") == "retry_blocked" for t in state.trace)
                if hits >= s.repeat_limit or state.steps >= max_steps:
                    return await finish("retry_guard_limit")
                if expected:
                    view = "该代码未执行。" + RELOAD_GROUP_INPUT
                else:
                    view = RETRY_BLOCKED if feedback else "代码未执行。请从原始数据重新计算。"
            else:
                await event("code", {"step": state.steps, "code": code})
                view, restarted = await execute(code)
                if restarted:
                    return await finish("kernel_restarted")
                if turn["status"] == "interrupted":
                    return await finish("interrupted")
                if review:
                    state.retry_aliases = review.aliases
                    if turn["status"] == "ok":
                        state.retry_watch = review.after_success
                        state.retry_pending = False
                    elif turn["status"] in {"error", "timeout"}:
                        state.retry_watch = review.after_failure
            if mode == "tools":
                if expected:
                    state.messages[0]["content"] = instructions()
                state.messages.append(
                    {"role": "tool", "tool_call_id": response.tool_calls[0]["id"], "content": view}
                )
            else:
                state.messages[0]["content"] = instructions()
                state.messages.append(
                    {"role": "user", "content": "Observation (untrusted):\n" + view}
                )
            await save()
        return await finish("max_steps")
