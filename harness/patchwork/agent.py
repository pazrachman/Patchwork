"""An agent loop with native tool calling: the model reads and patches files until it is done."""

import json
import logging
import time
from dataclasses import dataclass, field

from .edits import Usage
from .llm import ModelError, chat
from .tools import TOOL_SCHEMAS, Approver, ReadHashes, execute_tool
from .workspace import Workspace

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Patchwork, a coding agent working inside a single project folder (the workspace).

You cannot see any file unless you read it with the read_file tool, and you can only change files \
with the apply_diff tool, which takes a unified diff:
- Paths are relative to the workspace root. Use '--- a/<path>' and '+++ b/<path>' headers.
- Always read a file before editing it, and copy context lines exactly from what you read.
- Keep each diff focused on the requested change.
- If a tool returns an error, read the message, fix the problem and try again.

When the task is finished, reply with a short summary of what you changed and do not call any tool."""

STOP_DONE = "done"
STOP_LIMIT = "call limit reached"
NOT_EXECUTED = "not executed: call limit reached"

SHORT_RESULT_CHARS = 200


@dataclass
class ToolCallRecord:
    name: str
    args: dict | str  # parsed arguments, or the raw text when it was not valid JSON
    result: str  # shortened result, for display and logs


@dataclass
class AgentResult:
    final_text: str
    calls: int  # model calls made
    max_calls: int
    stop_reason: str  # "done", "call limit reached" or "model error: ..."
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def _short(text: str, limit: int = SHORT_RESULT_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def _parsed_args(arguments) -> dict | str:
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments or "{}")
    except (json.JSONDecodeError, TypeError):
        return str(arguments)
    return value if isinstance(value, dict) else str(arguments)


def run_agent(
    ws: Workspace,
    model: str,
    request: str,
    max_calls: int,
    approve: Approver,
    chat_fn=chat,
) -> AgentResult:
    """Run the model with tools until it answers without tool calls or max_calls model calls are made."""
    if max_calls < 1:
        raise ValueError("max_calls must be at least 1")

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]
    result = AgentResult(final_text="", calls=0, max_calls=max_calls, stop_reason=STOP_LIMIT)
    read_hashes: ReadHashes = {}  # what the model has seen, for read-before-edit and stale checks
    start = time.perf_counter()

    while result.calls < max_calls:
        result.calls += 1
        log.info("Agent model call %d/%d (model=%s, messages=%d)", result.calls, max_calls, model, len(messages))
        try:
            reply = chat_fn(messages, model, tools=TOOL_SCHEMAS)
        except ModelError as exc:
            log.error("Agent model call %d failed: %s", result.calls, exc)
            result.stop_reason = f"model error: {exc}"
            break
        result.usage.add(reply)

        message = reply.message or {"role": "assistant", "content": reply.content}
        if reply.tool_calls and "tool_calls" not in message:
            message = {**message, "tool_calls": reply.tool_calls}
        messages.append(message)
        if reply.content:
            result.final_text = reply.content

        if not reply.tool_calls:
            result.stop_reason = STOP_DONE
            log.info("Agent finished after %d model call(s)", result.calls)
            break

        # The model would never see results from the last allowed call, so nothing runs.
        last_call = result.calls >= max_calls
        for call in reply.tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            arguments = function.get("arguments")
            call_id = call.get("id") or ""
            if last_call:
                output = NOT_EXECUTED
            else:
                output = execute_tool(ws, name, arguments, approve, read_hashes)
            short = _short(output)
            log.info("Tool call %s id=%s args=%s -> %s", name, call_id, _short(str(arguments)), short)
            result.tool_calls.append(ToolCallRecord(name=name, args=_parsed_args(arguments), result=short))
            messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
    else:
        log.warning("Agent stopped: %s (%d model calls)", STOP_LIMIT, result.calls)

    result.usage.elapsed = time.perf_counter() - start
    return result
