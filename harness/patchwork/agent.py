"""An agent loop with native tool calling: the model reads and patches files until it is done."""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from .budget import BudgetError, BudgetGuard
from .edits import Usage
from .llm import ModelError, chat
from .sandbox import TestRun
from .tools import (
    DEFAULT_TEST_TIMEOUT,
    PATCH_APPLIED,
    TOOL_SCHEMAS,
    Approver,
    ReadHashes,
    TestRunner,
    changed_test_files,
    execute_tool,
    is_success,
    test_file_hashes,
)
from .tracing import workflow
from .workspace import Workspace

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Patchwork, a coding agent working inside a single project folder (the workspace).

You start with only the user's request: no file names and no file contents. Find your way with tools:
- list_files shows the files under a folder (default: the whole workspace) with their line counts.
- search finds a text (or, with regex=true, a regular expression) and returns 'path:line: text' hits.
- semantic_search finds program code (Python, not tests) by meaning (e.g. 'where are discounts applied') and returns \
'path:start-end name (score)' lines; follow up with read_lines.
- read_file returns a whole file; read_lines returns a line range, each line prefixed with its \
number and ': '. The prefix is not part of the file: never copy it into a diff.
Start by exploring: list the files or search for names from the request, then read what you need. \
For large files, search first and read only the relevant lines.

You can only change files with the apply_diff tool, which takes a unified diff:
- Paths are relative to the workspace root. Use '--- a/<path>' and '+++ b/<path>' headers.
- Always read a file (read_file or read_lines) before editing it, and copy context lines exactly \
from what you read.
- Keep each diff focused on the requested change. One diff may change several files.
- Only plain text edits, creates and deletes: no rename, copy, mode-change or binary lines.
- If a tool returns an error, read the message, fix the problem and try again.
- After every successful apply_diff the harness runs the full test suite and adds the result to \
the tool result. If tests fail, read the failure messages and fix the program in your next edit.
- Test files (anything under tests/, test_*.py, *_test.py, conftest.py) and test configuration \
(pytest.ini, .pytest.ini, pytest.toml, .pytest.toml, setup.cfg, tox.ini, pyproject.toml) are protected: they define \
the correct behavior. Never try to change them; fix the program instead.
- run_tests runs the tests without editing, e.g. to see the starting state.

When the task is finished, reply with a short summary of what you changed and do not call any tool."""

# Verification status at the end of a run
VERIFIED = "verified"
TESTS_FAILING = "tests failing"
UNVERIFIED = "unverified"
NO_EDITS = "no edits"
FAILED = "failed"  # the test files changed during the run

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
    stop_reason: str  # "done", "call limit reached", "budget limit reached (...)" or "model error: ..."
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    edits: int = 0  # successful apply_diff calls
    verification_status: str = NO_EDITS  # verified / tests failing / unverified / no edits / failed
    verification: str = "No edits"  # the line printed for the user, e.g. "Verified: 7 passed"
    last_test_run: TestRun | None = None  # the last test run after the last edit


@dataclass
class AgentEvent:
    """A step of the run, for live display.

    kind is "model_call" (before each model call), "tool_call" (before a tool runs, so it
    shows before any approval prompt), "test_run" (run_tests finished; see test_run) or
    "tool_result" (after it ran or was skipped).
    """

    kind: str
    call_number: int  # model call this step belongs to
    name: str = ""
    args: dict | str = ""
    output: str = ""  # full tool output (tool_result only)
    ok: bool = True  # tool_result only: False for errors, declined or skipped calls
    test_run: TestRun | None = None  # test_run only


EventHandler = Callable[[AgentEvent], None]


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


@workflow(name="agent_run")
def run_agent(
    ws: Workspace,
    model: str,
    request: str,
    max_calls: int,
    approve: Approver,
    chat_fn=chat,
    on_event: EventHandler | None = None,
    test_timeout: float = DEFAULT_TEST_TIMEOUT,
    test_runner: TestRunner | None = None,
    budget: BudgetGuard | None = None,
) -> AgentResult:
    """Run the model with tools until it answers without tool calls or max_calls model calls are made."""
    if max_calls < 1:
        raise ValueError("max_calls must be at least 1")

    def emit(event: AgentEvent) -> None:
        if on_event is not None:
            on_event(event)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},  # the model finds files itself
    ]
    result = AgentResult(final_text="", calls=0, max_calls=max_calls, stop_reason=STOP_LIMIT)
    read_hashes: ReadHashes = {}  # what the model has seen, for read-before-edit and stale checks
    tests_before = test_file_hashes(ws)  # protected files must be identical at the end
    start = time.perf_counter()
    log.info("Agent run start: model=%s max_calls=%d workspace=%s request=%r", model, max_calls, ws.root, request)

    while result.calls < max_calls:
        if budget is not None:
            try:
                budget.check(messages, model)
            except BudgetError as exc:  # the call is not made, so it is not counted or shown
                log.warning("Agent stopped before model call %d: %s", result.calls + 1, exc)
                result.stop_reason = str(exc)
                break
        result.calls += 1
        emit(AgentEvent("model_call", result.calls))
        log.info("Agent model call %d/%d (model=%s, messages=%d)", result.calls, max_calls, model, len(messages))
        try:
            reply = chat_fn(messages, model, tools=TOOL_SCHEMAS)
        except ModelError as exc:
            log.error("Agent model call %d failed: %s", result.calls, exc)
            result.stop_reason = f"model error: {exc}"
            break
        result.usage.add(reply)
        if budget is not None:
            budget.record(messages, model, reply)

        message = reply.message or {"role": "assistant", "content": reply.content}
        if reply.tool_calls and "tool_calls" not in message:
            message = {**message, "tool_calls": reply.tool_calls}
        messages.append(message)
        if reply.content:
            result.final_text = reply.content

        if not reply.tool_calls:
            result.stop_reason = STOP_DONE
            break

        # The model would never see results from the last allowed call, so nothing runs.
        last_call = result.calls >= max_calls
        for call in reply.tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            arguments = function.get("arguments")
            call_id = call.get("id") or ""
            args = _parsed_args(arguments)
            emit(AgentEvent("tool_call", result.calls, name, args))
            runs: list[TestRun] = []  # test runs made by this tool call

            def on_test_run(run: TestRun, n=result.calls, tool_name=name) -> None:
                runs.append(run)
                emit(AgentEvent("test_run", n, tool_name, test_run=run))

            if last_call:
                output = NOT_EXECUTED
            else:
                output = execute_tool(
                    ws, name, arguments, approve, read_hashes, test_timeout, on_test_run, test_runner
                )
            if name == "apply_diff" and output.startswith(PATCH_APPLIED):
                result.edits += 1
                result.last_test_run = runs[-1] if runs else None  # a new edit resets verification
            elif runs and result.edits:
                result.last_test_run = runs[-1]  # run_tests after an edit also counts
            ok = output != NOT_EXECUTED and is_success(output)
            emit(AgentEvent("tool_result", result.calls, name, args, output, ok))
            short = _short(output)
            log.info("Tool call %s id=%s args=%s -> %s", name, call_id, _short(str(arguments)), short)
            result.tool_calls.append(ToolCallRecord(name=name, args=args, result=short))
            messages.append({"role": "tool", "tool_call_id": call_id, "content": output})

    result.usage.elapsed = time.perf_counter() - start
    _verify(result, changed_test_files(tests_before, test_file_hashes(ws)))
    log.info("Agent verification: %s", result.verification)
    u = result.usage
    log.info(
        "Agent run end: stop=%s calls=%d/%d tool_calls=%d in=%s out=%s reasoning=%s cost=%s time=%.1fs",
        result.stop_reason, result.calls, max_calls, len(result.tool_calls),
        u.input_tokens, u.output_tokens, u.reasoning_tokens, u.cost, u.elapsed,
    )
    return result


def _verify(result: AgentResult, changed_tests: list[str]) -> None:
    """Set the verification status from the edits made and the last test run after the last edit."""
    run = result.last_test_run
    if changed_tests:
        status, text = FAILED, f"Failed: test files changed during the run: {', '.join(changed_tests)}"
    elif not result.edits:
        status, text = NO_EDITS, "No edits"
    elif run is None:
        status, text = UNVERIFIED, "Unverified: no tests ran after the last edit"
    elif run.status == "passed":
        status, text = VERIFIED, f"Verified: {run.passed} passed"
    elif run.status == "failed":
        detail = f"{run.failed} failed" + (f", {run.errors} errors" if run.errors else "")
        status, text = TESTS_FAILING, f"Tests failing: {detail}"
    else:  # no tests, error (Docker missing, test command broken), timeout
        status, text = UNVERIFIED, f"Unverified: {run.reason or run.status}"
    result.verification_status, result.verification = status, text

