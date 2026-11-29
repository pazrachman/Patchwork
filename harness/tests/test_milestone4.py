"""Milestone 4b tests: sandboxed test runs and the run_tests tool.

Everything here runs without Docker except the integration tests at the bottom, which are
skipped automatically when Docker is not available.
"""

import json
import subprocess

import pytest

from patchwork import sandbox, tools
from patchwork.agent import run_agent
from patchwork.sandbox import TestFailure, TestRun
from patchwork.tools import execute_tool, format_test_run
from patchwork.workspace import Workspace

FAILING_OUTPUT = """\
..F.F                                                                    [100%]
=================================== FAILURES ===================================
__________________________________ test_add ____________________________________
    def test_add():
>       assert add(1, 2) == 4
E       assert 3 == 4
=========================== short test summary info ============================
FAILED tests/test_calc.py::test_add - assert 3 == 4
FAILED tests/test_calc.py::test_div[1 - 0] - ZeroDivisionError: division by zero
2 failed, 3 passed in 0.12s
"""


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace(root)
    workspace.write("calc.py", "def add(a, b):\n    return a + b\n")
    return workspace


# ---------------------------------------------------------------- parsing pytest output


def test_parse_failures_reads_names_and_messages():
    assert sandbox.parse_failures(FAILING_OUTPUT) == [
        TestFailure("tests/test_calc.py::test_add", "assert 3 == 4"),
        # A " - " inside a parametrize id is part of the name, not the separator.
        TestFailure("tests/test_calc.py::test_div[1 - 0]", "ZeroDivisionError: division by zero"),
    ]


def test_parse_failures_without_message():
    assert sandbox.parse_failures("FAILED tests/test_x.py::test_y\n") == [TestFailure("tests/test_x.py::test_y", "")]


@pytest.mark.parametrize(
    "output, expected",
    [
        (FAILING_OUTPUT, {"failed": 2, "passed": 3}),
        ("........ [100%]\n8 passed in 0.03s\n", {"passed": 8}),
        ("1 failed, 2 passed, 1 skipped, 1 error, 3 warnings in 1.50s", {"failed": 1, "passed": 2, "skipped": 1, "errors": 1, "warnings": 3}),
        ("\nno tests ran in 0.01s\n", {}),
        ("garbage without a summary", {}),
    ],
)
def test_parse_counts(output, expected):
    assert sandbox.parse_counts(output) == expected


def test_trim_output_keeps_the_end():
    text = "start\n" + "x" * 10_000 + "\n2 failed, 3 passed in 0.1s"
    trimmed = sandbox.trim_output(text, 400)
    assert len(trimmed) < 500
    assert trimmed.startswith("start") and trimmed.endswith("2 failed, 3 passed in 0.1s")
    assert "characters trimmed" in trimmed


# ---------------------------------------------------------------- exit codes


@pytest.mark.parametrize(
    "code, counts, status, reason_part",
    [
        (0, {"passed": 4}, "passed", None),
        (0, {}, "no tests", "no test passed"),
        (1, {"failed": 1, "passed": 3}, "failed", None),
        (5, {}, "no tests", "no tests were collected"),
        (2, {}, "error", "interrupted"),
        (3, {}, "error", "internal error"),
        (4, {}, "error", "called incorrectly"),
        (137, {}, "error", "memory"),
        (99, {}, "error", "unexpected exit code 99"),
    ],
)
def test_exit_code_mapping(code, counts, status, reason_part):
    got_status, reason = sandbox.classify(code, counts)
    assert got_status == status
    if reason_part is None:
        assert reason is None
    else:
        assert reason_part in reason


# ---------------------------------------------------------------- Docker not available


def test_docker_not_installed(ws, monkeypatch):
    monkeypatch.setattr(sandbox, "DOCKER", "docker-command-that-does-not-exist-xyz")
    run = sandbox.run_tests(ws, timeout=5)
    assert run.status == "error"
    assert "Docker is not installed" in run.reason
    assert run.exit_code is None


def test_docker_not_running(ws, monkeypatch):
    def fake_docker(args, timeout, stdin=None):
        return subprocess.CompletedProcess(
            [sandbox.DOCKER, *args], 1, "", "Cannot connect to the Docker daemon at unix:///var/run/docker.sock.\n"
        )

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    run = sandbox.run_tests(ws, timeout=5)
    assert run.status == "error"
    assert run.reason.startswith("Docker is not running")
    assert "Cannot connect" in run.reason


def test_image_is_built_only_when_missing(monkeypatch):
    calls = []

    def fake_docker(args, timeout, stdin=None):
        calls.append(args[:2])
        code = 1 if args[:2] == ["image", "inspect"] else 0
        return subprocess.CompletedProcess(args, code, "", "")

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    sandbox.ensure_image()
    assert ["build", "-t"] in calls

    calls.clear()
    monkeypatch.setattr(sandbox, "_docker", lambda args, timeout, stdin=None: calls.append(args[:2]) or subprocess.CompletedProcess(args, 0, "", ""))
    sandbox.ensure_image()
    assert ["build", "-t"] not in calls


# ---------------------------------------------------------------- isolation details (no Docker)


def test_copy_skips_secrets_vcs_caches_and_does_not_follow_symlinks(ws, tmp_path):
    root = ws.root
    (root / ".env").write_text("OPENROUTER_API_KEY=secret")
    (root / ".env.local").write_text("RESPAN_API_KEY=secret")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "calc.cpython-312.pyc").write_bytes(b"\0")
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("do not copy")
    (root / "link.txt").symlink_to(outside)

    dest = tmp_path / "copy"
    sandbox.copy_workspace(ws, dest)

    assert (dest / "calc.py").exists()
    for name in (".env", ".env.local", ".git", "__pycache__"):
        assert not (dest / name).exists(), name
    assert (dest / "link.txt").is_symlink()  # copied as a link, the target's content isn't copied


def test_docker_command_is_isolated(tmp_path):
    cmd = sandbox.docker_command(tmp_path, "patchwork-test-abc")
    joined = " ".join(cmd)
    for flag in ("--rm", "--network none", "--memory 512m", "--cpus 1", "--name patchwork-test-abc"):
        assert flag in joined
    assert f"-v {tmp_path}:/work -w /work patchwork-sandbox python -m pytest -q -rf -p no:cacheprovider" in joined
    assert not any(part in ("-e", "--env", "--env-file") or part.startswith("--env") for part in cmd)


# ---------------------------------------------------------------- run_tests tool and agent


def failed_run():
    return TestRun(
        command="docker run ... patchwork-sandbox python -m pytest -q -rf -p no:cacheprovider",
        timeout=60, status="failed", passed=3, failed=1,
        failures=[TestFailure("tests/test_calc.py::test_add", "assert 3 == 4")],
        exit_code=1, output="3 passed, 1 failed in 0.1s",
    )


def test_run_tests_tool_reports_summary_failures_status_and_output(ws, monkeypatch):
    seen = []
    monkeypatch.setattr(tools, "default_test_runner", lambda w, timeout: seen.append(timeout) or failed_run())
    received = []
    output = execute_tool(ws, "run_tests", "{}", lambda d: True, None, 42, received.append)

    assert seen == [42]
    assert received and received[0].failed == 1
    assert output.startswith("Tests failed: 3 passed, 1 failed (exit code 1).")
    assert "- tests/test_calc.py::test_add: assert 3 == 4" in output
    assert "Output (trimmed):\n3 passed, 1 failed in 0.1s" in output


def test_run_tests_tool_accepts_empty_arguments(ws, monkeypatch):
    monkeypatch.setattr(tools, "default_test_runner", lambda w, timeout: failed_run())
    assert execute_tool(ws, "run_tests", "", lambda d: True).startswith("Tests failed")
    assert execute_tool(ws, "run_tests", None, lambda d: True).startswith("Tests failed")


def test_unavailable_sandbox_is_an_error_for_the_model():
    run = TestRun(command="", timeout=60, status="error", reason="Docker is not running (...)")
    text = format_test_run(run)
    assert text.startswith("Error: tests could not run (error): Docker is not running")
    assert "no exit code" in text


def test_agent_emits_test_run_event_and_passes_timeout(ws, monkeypatch):
    from test_milestone3 import FakeChat, reply, tool_call

    timeouts = []
    monkeypatch.setattr(tools, "default_test_runner", lambda w, timeout: timeouts.append(timeout) or failed_run())
    events = []
    fake = FakeChat(reply(tool_calls=[tool_call("t1", "run_tests")]), reply("1 test fails"))
    result = run_agent(ws, "fake/model", "run the tests", 3, lambda d: True, fake, events.append, test_timeout=17)

    assert timeouts == [17]
    test_events = [e for e in events if e.kind == "test_run"]
    assert len(test_events) == 1 and test_events[0].test_run.failed == 1
    tool_msg = [m for m in fake.sent[1] if m["role"] == "tool"][0]
    assert tool_msg["tool_call_id"] == "t1" and tool_msg["content"].startswith("Tests failed")
    assert result.stop_reason == "done"


def test_cli_prints_command_counts_and_failures(ws, tmp_path, monkeypatch):
    from test_milestone3 import FakeChat, reply, run_cli, tool_call

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tools, "default_test_runner", lambda w, timeout: failed_run())
    fake = FakeChat(reply(tool_calls=[tool_call("t1", "run_tests")]), reply("One test fails."))
    out = run_cli(monkeypatch, fake, ws, "run tests\nexit\n", "--test-timeout", "30")

    assert "test timeout: 30s" in out
    assert "→ run_tests (sandbox, timeout 30s)" in out
    assert "$ docker run ... patchwork-sandbox python -m pytest" in out
    assert "3 passed, 1 failed" in out
    assert "✗ tests/test_calc.py::test_add: assert 3 == 4" in out
    assert "✓ Tests failed" not in out  # no duplicate result line


# ---------------------------------------------------------------- integration: real Docker


def _docker_available() -> bool:
    try:
        sandbox.check_docker()
    except sandbox.SandboxError:
        return False
    return True


needs_docker = pytest.mark.skipif(not _docker_available(), reason="Docker is not available")

INTEGRATION_TESTS = '''\
import os
import socket

import pytest

from calc import add


def test_add():
    assert add(1, 2) == 3


def test_add_wrong():
    assert add(1, 2) == 4


def test_no_secrets_in_environment():
    assert "PATCHWORK_FAKE_SECRET" not in os.environ
    assert not any("API_KEY" in name for name in os.environ)


def test_no_network():
    with pytest.raises(OSError):
        socket.create_connection(("1.1.1.1", 53), timeout=3)


def test_env_file_was_not_copied():
    assert not os.path.exists(".env")
'''


@needs_docker
def test_sandbox_runs_real_tests_isolated(ws, monkeypatch):
    monkeypatch.setenv("PATCHWORK_FAKE_SECRET", "sk-should-not-leak")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-leak")
    (ws.root / ".env").write_text("OPENROUTER_API_KEY=sk-should-not-leak\n")
    ws.write("tests/test_calc.py", INTEGRATION_TESTS)

    run = sandbox.run_tests(ws, timeout=180)  # generous: the first run may build the image

    assert run.status == "failed", run.output
    assert (run.passed, run.failed) == (4, 1), run.output
    assert [f.name for f in run.failures] == ["tests/test_calc.py::test_add_wrong"]
    assert "assert 3 == 4" in run.failures[0].message
    assert run.exit_code == 1
    assert "sk-should-not-leak" not in run.command
    assert not list(ws.root.glob("**/__pycache__"))  # the real workspace was not touched


@needs_docker
def test_sandbox_timeout_removes_container(ws):
    sandbox.ensure_image()
    ws.write("tests/test_slow.py", "import time\n\ndef test_slow():\n    time.sleep(60)\n")

    run = sandbox.run_tests(ws, timeout=5)

    assert run.status == "timeout"
    assert "5 seconds" in run.reason
    name = run.command.split("--name ")[1].split()[0]
    ps = subprocess.run(["docker", "ps", "-aq", "--filter", f"name={name}"], capture_output=True, text=True)
    assert ps.stdout.strip() == ""
