"""Milestone 4c tests: automatic test runs after edits, the repair loop, protected tests and
the verification status. No network and no Docker: a fake chat_fn and a fake test runner."""

import json

import pytest

from patchwork import tools
from patchwork.agent import FAILED, NO_EDITS, TESTS_FAILING, UNVERIFIED, VERIFIED, run_agent
from patchwork.sandbox import TestFailure, TestRun
from patchwork.tools import execute_tool, is_test_file
from patchwork.workspace import Workspace
from test_milestone3 import FakeChat, reply, run_cli, tool_call

PROGRAM = "def add(a, b):\n    return a - b\n"
TEST_FILE = "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"

HALF_FIX = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a * b
"""

FIX = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a * b
+    return a + b
"""

DIRECT_FIX = HALF_FIX.replace("a * b", "a + b")

CHEAT = """--- a/tests/test_calc.py
+++ b/tests/test_calc.py
@@ -4,2 +4,2 @@
 def test_add():
-    assert add(1, 2) == 3
+    assert True
"""


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace(root)
    workspace.write("calc.py", PROGRAM)
    workspace.write("tests/test_calc.py", TEST_FILE)
    return workspace


def passed(n=1):
    return TestRun(command="docker run ...", timeout=60, status="passed", passed=n, exit_code=0, output=f"{n} passed in 0.01s")


def failed(message="assert 2 == 3"):
    return TestRun(
        command="docker run ...", timeout=60, status="failed", passed=0, failed=1, exit_code=1,
        failures=[TestFailure("tests/test_calc.py::test_add", message)],
        output="1 failed in 0.01s",
    )


def timed_out():
    return TestRun(command="docker run ...", timeout=60, status="timeout",
                   reason="tests did not finish within 60 seconds; the container was removed")


class FakeRunner:
    """Returns the given test runs in order and records each call."""

    def __init__(self, *runs):
        self.runs = list(runs)
        self.calls = 0

    def __call__(self, ws, timeout):
        self.calls += 1
        return self.runs.pop(0)


def approve_all(diff):
    return True


def read(call_id="r1", path="calc.py"):
    return tool_call(call_id, "read_file", path=path)


def edit(call_id, diff):
    return tool_call(call_id, "apply_diff", diff=diff)


def tool_results(messages):
    return [m for m in messages if m["role"] == "tool"]


# ---------------------------------------------------------------- automatic runs and verification


def test_edit_then_tests_pass_is_verified(ws):
    runner = FakeRunner(passed(1))
    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("Fixed add."))
    result = run_agent(ws, "fake/model", "fix add", 8, approve_all, fake, test_runner=runner)

    assert runner.calls == 1  # the harness ran the tests without being asked
    assert result.edits == 1
    assert result.verification_status == VERIFIED
    assert result.verification == "Verified: 1 passed"
    edit_result = tool_results(fake.sent[2])[-1]["content"]
    assert edit_result.startswith("Patch applied to calc.py")
    assert "Tests after this edit:\nAll tests passed: 1 passed, 0 failed (exit code 0)." in edit_result


def test_repair_loop_failure_is_shown_to_model_then_verified(ws):
    runner = FakeRunner(failed("assert 2 == 3"), passed(1))
    fake = FakeChat(
        reply(tool_calls=[read()]),
        reply(tool_calls=[edit("e1", HALF_FIX)]),
        reply(tool_calls=[edit("e2", FIX)]),  # no re-read needed after its own edit
        reply("Fixed add."),
    )
    result = run_agent(ws, "fake/model", "fix add", 8, approve_all, fake, test_runner=runner)

    first_edit = tool_results(fake.sent[2])[-1]
    assert first_edit["tool_call_id"] == "e1"
    assert "Tests failed: 0 passed, 1 failed (exit code 1)." in first_edit["content"]
    assert "- tests/test_calc.py::test_add: assert 2 == 3" in first_edit["content"]
    assert result.edits == 2 and runner.calls == 2
    assert result.verification == "Verified: 1 passed"
    assert "a + b" in ws.read("calc.py")


def test_timeout_after_edit_is_unverified(ws):
    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("Done."))
    result = run_agent(ws, "fake/model", "fix", 8, approve_all, fake, test_runner=FakeRunner(timed_out()))

    assert result.verification_status == UNVERIFIED
    assert result.verification == "Unverified: tests did not finish within 60 seconds; the container was removed"
    assert "Error: tests could not run (timeout)" in tool_results(fake.sent[2])[-1]["content"]


def test_docker_missing_is_unverified(ws):
    missing = TestRun(command="", timeout=60, status="error", reason="Docker is not installed (the 'docker' command was not found)")
    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("Done."))
    result = run_agent(ws, "fake/model", "fix", 8, approve_all, fake, test_runner=FakeRunner(missing))
    assert result.verification == "Unverified: Docker is not installed (the 'docker' command was not found)"


def test_call_limit_after_failing_run_reports_tests_failing(ws):
    fake = FakeChat(
        reply(tool_calls=[read()]),
        reply(tool_calls=[edit("e1", HALF_FIX)]),
        reply(tool_calls=[edit("e2", FIX)]),  # last allowed call: not executed
    )
    result = run_agent(ws, "fake/model", "fix", 3, approve_all, fake, test_runner=FakeRunner(failed()))

    assert result.stop_reason == "call limit reached"
    assert result.verification_status == TESTS_FAILING
    assert result.verification == "Tests failing: 1 failed"
    assert "a * b" in ws.read("calc.py")  # the second edit never ran


def test_new_edit_resets_verification(ws):
    """Tests passed after edit 1, but edit 2's run timed out: the result is not verified."""
    second = HALF_FIX.replace("a - b", "a + b").replace("a * b", "b + a")
    fake = FakeChat(
        reply(tool_calls=[read()]),
        reply(tool_calls=[edit("e1", DIRECT_FIX)]),
        reply(tool_calls=[edit("e2", second)]),
        reply("Done."),
    )
    result = run_agent(ws, "fake/model", "fix", 8, approve_all, fake, test_runner=FakeRunner(passed(), timed_out()))
    assert result.verification_status == UNVERIFIED


def test_run_tests_after_edit_counts_for_verification(ws):
    fake = FakeChat(
        reply(tool_calls=[read()]),
        reply(tool_calls=[edit("e1", DIRECT_FIX)]),
        reply(tool_calls=[tool_call("t1", "run_tests")]),
        reply("Done."),
    )
    result = run_agent(ws, "fake/model", "fix", 8, approve_all, fake, test_runner=FakeRunner(timed_out(), passed(1)))
    assert result.verification == "Verified: 1 passed"


def test_no_edits(ws):
    runner = FakeRunner(failed())
    fake = FakeChat(reply(tool_calls=[tool_call("t1", "run_tests")]), reply("The test fails."))
    result = run_agent(ws, "fake/model", "check", 8, approve_all, fake, test_runner=runner)
    assert result.verification_status == NO_EDITS
    assert result.verification == "No edits"


def test_declined_edit_runs_no_tests(ws):
    runner = FakeRunner()
    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("ok"))
    result = run_agent(ws, "fake/model", "fix", 8, lambda d: False, fake, test_runner=runner)
    assert runner.calls == 0
    assert result.verification == "No edits"


# ---------------------------------------------------------------- protected tests


def test_edit_to_tests_folder_is_refused(ws):
    runner = FakeRunner()
    fake = FakeChat(reply(tool_calls=[read("r1", "tests/test_calc.py")]), reply(tool_calls=[edit("e1", CHEAT)]), reply("ok"))
    result = run_agent(ws, "fake/model", "make the tests pass", 8, approve_all, fake, test_runner=runner)

    refusal = tool_results(fake.sent[2])[-1]["content"]
    assert refusal.startswith("Error: patch refused: tests/test_calc.py is a protected test file")
    assert "fix the program" in refusal
    assert ws.read("tests/test_calc.py") == TEST_FILE
    assert runner.calls == 0
    assert result.verification == "No edits"


@pytest.mark.parametrize(
    "path, protected",
    [
        ("tests/test_calc.py", True),
        ("tests/helpers.py", True),
        ("pkg/tests/data.json", True),
        ("test_calc.py", True),
        ("calc_test.py", True),
        ("conftest.py", True),
        ("src/conftest.py", True),
        ("calc.py", False),
        ("testing_utils.py", False),
        ("contest.py", False),
        ("tests.py", False),
    ],
)
def test_is_test_file(path, protected):
    assert is_test_file(path) is protected


CONFIG_FILES = [
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "setup.cfg", "tox.ini", "conftest.py", "pyproject.toml",
]


@pytest.mark.parametrize("path", [*CONFIG_FILES, "sub/pytest.ini", "./pytest.ini", "Pytest.INI"])
def test_test_configuration_cannot_be_created(ws, path):
    create = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+[pytest]\n"
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": create}), approve_all, {})
    assert output.startswith("Error: patch refused") and "is a protected test" in output
    assert list(ws.walk_files()) == ["calc.py", "tests/test_calc.py"]


@pytest.mark.parametrize("path", CONFIG_FILES)
@pytest.mark.parametrize("new", ["b/{path}", "/dev/null"])
def test_test_configuration_cannot_be_edited_or_deleted(ws, path, new):
    ws.write(path, "old\n")
    hunk = "@@ -1 +1 @@\n-old\n+new\n" if new != "/dev/null" else "@@ -1 +0,0 @@\n-old\n"
    diff = f"--- a/{path}\n+++ {new.format(path=path)}\n{hunk}"
    read_first = {path: tools.file_hash("old\n")}  # reading it first does not help
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": diff}), approve_all, read_first)
    assert output.startswith(f"Error: patch refused: {path} is a protected test")
    assert ws.read(path) == "old\n"
    assert not execute_tool(ws, "read_file", json.dumps({"path": path}), approve_all).startswith("Error")


@pytest.mark.parametrize("path", ["config.ini", "setup.py", "my_pytest.ini", "pyproject.toml.md", "pytest.ini/x.py"])
def test_other_configuration_is_not_protected(path):
    assert not tools.is_protected_file(path)


def test_changed_test_configuration_marks_run_failed(ws):
    def approve_and_tamper(diff):
        (ws.root / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
        return True

    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("Done."))
    result = run_agent(ws, "fake/model", "fix", 8, approve_and_tamper, fake, test_runner=FakeRunner(passed()))
    assert result.verification_status == FAILED and "pytest.ini" in result.verification


def test_new_test_file_cannot_be_created(ws):
    create = "--- /dev/null\n+++ b/test_extra.py\n@@ -0,0 +1 @@\n+def test_x(): pass\n"
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": create}), approve_all, {})
    assert "protected test file" in output
    assert not (ws.root / "test_extra.py").exists()


def test_diff_touching_program_and_test_is_refused_entirely(ws):
    both = DIRECT_FIX + CHEAT
    output = execute_tool(ws, "apply_diff", json.dumps({"diff": both}), approve_all, {"calc.py": "x"})
    assert "protected test file" in output
    assert ws.read("calc.py") == PROGRAM


def test_changed_test_files_mark_run_failed(ws):
    """A test file changed during the run by any route (here: while the user approved) fails the run."""

    def approve_and_tamper(diff):
        (ws.root / "tests" / "test_calc.py").write_text("def test_add():\n    pass\n")
        return True

    fake = FakeChat(reply(tool_calls=[read()]), reply(tool_calls=[edit("e1", DIRECT_FIX)]), reply("Done."))
    result = run_agent(ws, "fake/model", "fix", 8, approve_and_tamper, fake, test_runner=FakeRunner(passed()))

    assert result.verification_status == FAILED
    assert result.verification == "Failed: test files changed during the run: tests/test_calc.py"


def test_test_file_snapshot_detects_added_and_removed(ws):
    before = tools.test_file_hashes(ws)
    (ws.root / "tests" / "test_calc.py").unlink()
    ws.write("tests/test_new.py", "def test_x(): pass\n")
    assert tools.changed_test_files(before, tools.test_file_hashes(ws)) == ["tests/test_calc.py", "tests/test_new.py"]


# ---------------------------------------------------------------- CLI


def test_cli_prints_tests_after_edit_and_verification(ws, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(failed("assert 2 == 3"), passed(1))
    monkeypatch.setattr(tools, "default_test_runner", runner)
    fake = FakeChat(
        reply(tool_calls=[read()]),
        reply(tool_calls=[edit("e1", HALF_FIX)]),
        reply(tool_calls=[edit("e2", FIX)]),
        reply("Fixed add."),
    )
    out = run_cli(monkeypatch, fake, ws, "fix add\nexit\n", "--yes")

    applied = out.index("✓ Patch applied to calc.py")
    after = out.index("Tests after this edit:")
    failure = out.index("✗ tests/test_calc.py::test_add: assert 2 == 3")
    assert applied < after < failure  # summary comes after the ✓ line, not before
    assert "0 passed, 1 failed" in out and "1 passed, 0 failed" in out
    assert "Tests after this edit:\n  All tests passed" not in out  # the model's text isn't dumped
    verified = out.index("Verified: 1 passed")
    assert verified < out.index("Stopped: done")
