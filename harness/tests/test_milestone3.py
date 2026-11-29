"""Milestone 3a tests: native tool calling and the agent loop (no real model calls)."""

import json

import pytest

from patchwork.agent import NOT_EXECUTED, STOP_DONE, STOP_LIMIT, AgentEvent, run_agent
from patchwork.llm import ChatResult, ModelError
from patchwork.tools import TOOL_SCHEMAS, execute_tool
from patchwork.workspace import Workspace

ORIGINAL = "def total(a, b):\n    return a + b\n\n\nprint(total(1, 2))\n"

GOOD_DIFF = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def total(a, b):
-    return a + b
+    return (a + b) * 2
"""


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace(root)
    workspace.write("calc.py", ORIGINAL)
    return workspace


def approve_all(diff):
    return True


def tool_call(call_id, name, **args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def reply(content=None, tool_calls=None):
    tool_calls = tool_calls or []
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatResult(content, "fake/model", 50, 10, 0.0001, 0.1, 1, tool_calls=tool_calls, message=message)


class FakeChat:
    """Answers with the given replies in order and records what it was sent."""

    def __init__(self, *replies, expect_tools=True):
        self.expect_tools = expect_tools
        self.replies = list(replies)
        self.sent = []  # snapshot of messages for each call

    def __call__(self, messages, model, tools=None):
        if self.expect_tools:
            assert tools == TOOL_SCHEMAS
        self.sent.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("model called more times than expected")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def tool_messages(messages):
    return [m for m in messages if m["role"] == "tool"]


def test_read_then_patch_then_done(ws):
    approved = []
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "read_file", path="calc.py")]),
        reply(tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)]),
        reply("Doubled the total."),
    )
    result = run_agent(ws, "fake/model", "double the total", 10, lambda d: approved.append(d) or True, fake)

    assert result.stop_reason == STOP_DONE
    assert result.final_text == "Doubled the total."
    assert result.calls == 3
    assert [c.name for c in result.tool_calls] == ["read_file", "apply_diff"]
    assert result.tool_calls[0].args == {"path": "calc.py"}
    assert "(a + b) * 2" in ws.read("calc.py")
    assert len(approved) == 1
    # The model saw the file contents in the read_file result.
    assert tool_messages(fake.sent[1])[0]["content"] == ORIGINAL
    assert result.usage.calls == 3
    assert result.usage.input_tokens == 150


def test_tool_result_carries_matching_tool_call_id(ws):
    fake = FakeChat(
        reply(tool_calls=[
            tool_call("call_A", "read_file", path="calc.py"),
            tool_call("call_B", "read_file", path="missing.py"),
        ]),
        reply("done"),
    )
    run_agent(ws, "fake/model", "look", 5, approve_all, fake)

    second = fake.sent[1]
    assert second[2]["role"] == "assistant" and second[2]["tool_calls"][0]["id"] == "call_A"
    results = tool_messages(second)
    assert [m["tool_call_id"] for m in results] == ["call_A", "call_B"]
    assert results[0]["content"] == ORIGINAL
    assert "not found" in results[1]["content"]


def test_unknown_tool_returns_error_to_model(ws):
    fake = FakeChat(reply(tool_calls=[tool_call("x1", "delete_everything", path="calc.py")]), reply("ok"))
    result = run_agent(ws, "fake/model", "go", 5, approve_all, fake)

    error = tool_messages(fake.sent[1])[0]
    assert error["tool_call_id"] == "x1"
    assert "unknown tool" in error["content"]
    assert result.stop_reason == STOP_DONE
    assert ws.read("calc.py") == ORIGINAL


def test_path_outside_workspace_is_refused(ws, tmp_path):
    (tmp_path / "secret.txt").write_text("top secret")
    output = execute_tool(ws, "read_file", json.dumps({"path": "../secret.txt"}), approve_all)
    assert output.startswith("Error") and "outside the workspace" in output
    assert "top secret" not in output

    evil = GOOD_DIFF.replace("a/calc.py", "a/../evil.py").replace("b/calc.py", "b/../evil.py")
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": evil}), approve_all)
    assert output.startswith("Error")
    assert not (tmp_path / "evil.py").exists()


def test_loop_stops_at_max_calls(ws):
    endless = [reply(tool_calls=[tool_call(f"c{i}", "read_file", path="calc.py")]) for i in range(5)]
    fake = FakeChat(*endless)
    result = run_agent(ws, "fake/model", "loop forever", 3, approve_all, fake)

    assert result.stop_reason == STOP_LIMIT
    assert result.calls == 3 and result.max_calls == 3
    assert len(fake.sent) == 3
    assert len(result.tool_calls) == 3
    assert [c.result for c in result.tool_calls][-1] == NOT_EXECUTED
    assert all(c.result == ORIGINAL.strip() for c in result.tool_calls[:2])


def test_tool_calls_from_last_allowed_call_are_not_executed(ws):
    approved = []
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "read_file", path="calc.py")]),
        reply(tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)]),
    )
    result = run_agent(ws, "fake/model", "double it", 2, lambda d: approved.append(d) or True, fake)

    assert result.stop_reason == STOP_LIMIT
    assert [(c.name, c.result) for c in result.tool_calls] == [
        ("read_file", ORIGINAL.strip()),
        ("apply_diff", NOT_EXECUTED),
    ]
    assert approved == []  # the user was not even asked
    assert ws.read("calc.py") == ORIGINAL


def test_model_error_stops_loop(ws):
    fake = FakeChat(ModelError("HTTP 500: boom"))
    result = run_agent(ws, "fake/model", "go", 3, approve_all, fake)
    assert result.stop_reason == "model error: HTTP 500: boom"
    assert result.calls == 1


@pytest.mark.parametrize(
    "name, arguments, expected",
    [
        ("read_file", "{not json", "not valid JSON"),
        ("read_file", "[]", "must be a JSON object"),
        ("read_file", "{}", "missing required argument 'path'"),
        ("apply_diff", json.dumps({"diff": 3}), "must be a non-empty string"),
    ],
)
def test_bad_arguments_return_errors(ws, name, arguments, expected):
    output = execute_tool(ws, name, arguments, approve_all)
    assert output.startswith("Error") and expected in output


def test_declined_and_broken_patches_leave_file_intact(ws):
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": GOOD_DIFF}), lambda d: False)
    assert "declined" in output
    assert ws.read("calc.py") == ORIGINAL

    asked = []
    broken = GOOD_DIFF.replace("return a + b", "return x - y")
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": broken}), lambda d: asked.append(d) or True)
    assert output.startswith("Error: patch rejected")
    assert asked == []  # the user is not asked to approve a patch that cannot apply
    assert ws.read("calc.py") == ORIGINAL


def test_parse_response_keeps_tool_calls_and_raw_message():
    from patchwork.llm import _parse_response

    call = tool_call("c1", "read_file", path="calc.py")
    data = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}
    result = _parse_response(data, "m", 0.0, 1)
    assert result.content is None
    assert result.tool_calls == [call]
    assert result.message["tool_calls"] == [call]

    plain = _parse_response({"choices": [{"message": {"role": "assistant", "content": None}}]}, "m", 0.0, 1)
    assert plain.content == "" and plain.tool_calls == []


SECOND_DIFF = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def total(a, b):
-    return (a + b) * 2
+    return (a + b) * 3
"""


def run_tool(ws, hashes, name, approve=approve_all, **args):
    return execute_tool(ws, name, json.dumps(args), approve, hashes)


def test_apply_diff_refuses_unread_file(ws):
    hashes = {}
    asked = []
    output = run_tool(ws, hashes, "apply_diff", lambda d: asked.append(d) or True, diff=GOOD_DIFF)
    assert output.startswith("Error: patch refused") and "has not been read" in output
    assert asked == []
    assert ws.read("calc.py") == ORIGINAL


def test_apply_diff_refuses_file_changed_since_read(ws):
    hashes = {}
    run_tool(ws, hashes, "read_file", path="calc.py")
    ws.write("calc.py", ORIGINAL + "# edited by someone else\n")
    output = run_tool(ws, hashes, "apply_diff", diff=GOOD_DIFF)
    assert output.startswith("Error: patch refused") and "changed since you last read it" in output
    assert "(a + b) * 2" not in ws.read("calc.py")

    # Reading again makes the edit possible.
    run_tool(ws, hashes, "read_file", path="calc.py")
    assert run_tool(ws, hashes, "apply_diff", diff=GOOD_DIFF).startswith("Patch applied")


def test_file_changed_while_user_was_approving_is_refused(ws):
    hashes = {}
    run_tool(ws, hashes, "read_file", path="calc.py")

    def approve_but_meanwhile_edit(diff):
        ws.write("calc.py", ORIGINAL + "# sneaky\n")
        return True

    output = run_tool(ws, hashes, "apply_diff", approve_but_meanwhile_edit, diff=GOOD_DIFF)
    assert "changed since you last read it" in output
    assert "(a + b) * 2" not in ws.read("calc.py")


def test_second_edit_without_rereading(ws):
    hashes = {}
    run_tool(ws, hashes, "read_file", path="./calc.py")  # path spelling is normalised
    assert run_tool(ws, hashes, "apply_diff", diff=GOOD_DIFF).startswith("Patch applied")
    assert run_tool(ws, hashes, "apply_diff", diff=SECOND_DIFF).startswith("Patch applied")
    assert "(a + b) * 3" in ws.read("calc.py")


def test_new_file_can_be_created_without_reading(ws):
    new_file = """--- /dev/null
+++ b/util.py
@@ -0,0 +1 @@
+X = 1
"""
    hashes = {}
    assert run_tool(ws, hashes, "apply_diff", diff=new_file).startswith("Patch applied")
    assert ws.read("util.py") == "X = 1\n"
    assert "util.py" in hashes


def test_agent_refuses_edit_before_read(ws):
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "apply_diff", diff=GOOD_DIFF)]),
        reply(tool_calls=[tool_call("c2", "read_file", path="calc.py")]),
        reply(tool_calls=[tool_call("c3", "apply_diff", diff=GOOD_DIFF)]),
        reply(tool_calls=[tool_call("c4", "apply_diff", diff=SECOND_DIFF)]),
        reply("done"),
    )
    result = run_agent(ws, "fake/model", "edit", 10, approve_all, fake)
    results = [c.result for c in result.tool_calls]
    assert "has not been read" in results[0]
    assert results[2].startswith("Patch applied")
    assert results[3].startswith("Patch applied")
    assert "(a + b) * 3" in ws.read("calc.py")


def test_on_event_reports_each_step_in_order(ws):
    events = []
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "read_file", path="calc.py")]),
        reply(tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)]),
        reply("done"),
    )
    run_agent(ws, "fake/model", "edit", 5, lambda d: False, fake, on_event=events.append)

    assert [(e.kind, e.call_number, e.name) for e in events] == [
        ("model_call", 1, ""),
        ("tool_call", 1, "read_file"),
        ("tool_result", 1, "read_file"),
        ("model_call", 2, ""),
        ("tool_call", 2, "apply_diff"),
        ("tool_result", 2, "apply_diff"),
        ("model_call", 3, ""),
    ]
    read_result, declined_result = events[2], events[5]
    assert read_result.ok and read_result.output == ORIGINAL
    assert not declined_result.ok and "declined" in declined_result.output


def test_first_user_message_is_the_request_alone(ws):
    fake = FakeChat(reply("nothing to do"))
    run_agent(ws, "fake/model", "hello", 2, approve_all, fake)
    assert fake.sent[0][1] == {"role": "user", "content": "hello"}  # milestone 5a: no file list


# ---------------------------------------------------------------- CLI (agent mode)

from typer.testing import CliRunner  # noqa: E402

from patchwork import cli  # noqa: E402


@pytest.fixture
def cli_env(tmp_path, monkeypatch, ws):
    monkeypatch.chdir(tmp_path)  # .patchwork/ log folder goes here
    return ws


def run_cli(monkeypatch, fake, ws, stdin, *extra):
    monkeypatch.setattr(cli, "chat", fake)
    result = CliRunner().invoke(
        cli.app, ["run", "-w", str(ws.root), "-m", "fake/model", *extra], input=stdin
    )
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    return result.output


def agent_replies():
    return [
        reply(tool_calls=[tool_call("c1", "read_file", path="calc.py")]),
        reply(tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)]),
        reply("Doubled the total."),
    ]


def test_cli_agent_mode_is_default_and_applies_after_confirm(cli_env, monkeypatch):
    out = run_cli(monkeypatch, FakeChat(*agent_replies()), cli_env, "double it\ny\nexit\n")

    assert "edit mode: agent | max calls: 8" in out
    assert "→ read_file calc.py" in out
    assert "✓ 5 lines" in out
    assert "→ apply_diff calc.py (+1 -1)" in out
    assert "+    return (a + b) * 2" in out  # the diff was shown before asking
    assert "Apply this change?" in out
    assert "Doubled the total." in out
    assert "Stopped: done | model calls: 3/8 | input tokens: 150 | output tokens: 30" in out
    assert "(a + b) * 2" in cli_env.read("calc.py")


def test_cli_agent_decline_leaves_file_unchanged(cli_env, monkeypatch):
    out = run_cli(monkeypatch, FakeChat(*agent_replies()), cli_env, "double it\nn\nexit\n", "--max-calls", "5")
    assert "max calls: 5" in out
    assert "✗ The user declined this change." in out
    assert "model calls: 3/5" in out
    assert cli_env.read("calc.py") == ORIGINAL


def test_cli_yes_skips_prompt_and_reports_call_limit(cli_env, monkeypatch):
    fake = FakeChat(*agent_replies()[:2])
    out = run_cli(monkeypatch, fake, cli_env, "double it\nexit\n", "--yes", "--max-calls", "2")
    assert "Apply this change?" not in out
    assert "✗ not executed: call limit reached" in out
    assert "Stopped: call limit reached | model calls: 2/2" in out
    assert cli_env.read("calc.py") == ORIGINAL


def test_cli_unavailable_usage_is_shown(cli_env, monkeypatch):
    no_cost = reply("ok")
    no_cost.cost = None
    no_cost.reasoning_tokens = None
    out = run_cli(monkeypatch, FakeChat(no_cost), cli_env, "anything\nexit\n")
    assert "(reasoning: unavailable)" in out and "cost: unavailable" in out


def test_cli_empty_workspace_creates_file_in_whole_mode(tmp_path, monkeypatch):
    root = tmp_path / "empty"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    created = ChatResult("FILE: hello.py\n```python\nprint('hi')\n```", "fake/model", 5, 5, 0.0, 0.1, 1)
    fake = FakeChat(created, expect_tools=False)
    out = run_cli(monkeypatch, fake, Workspace(root), "make hello\nexit\n")
    assert "Created hello.py" in out
    assert (root / "hello.py").read_text() == "print('hi')\n"
