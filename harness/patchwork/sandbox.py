"""Run a workspace's unit tests in a disposable, isolated Docker container.

Each run copies the workspace into a fresh temp folder, so the tests can't change the real
files. The container has no network, limited memory, CPU and process count, no Linux
capabilities, and runs as the current user rather than root. No environment variables are
passed in, so API keys stay outside. The image build may use the network; test runs never do.
"""

import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .workspace import IGNORED_NAMES, Workspace

log = logging.getLogger(__name__)

IMAGE = "patchwork-sandbox"
DOCKERFILE = Path(__file__).parent / "sandbox_image" / "Dockerfile"
DOCKER = "docker"  # the docker CLI; a module constant so tests can point it elsewhere

PYTEST_ARGS = ["python", "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider"]
BUILD_TIMEOUT = 600  # seconds; the first build pulls python:3.12-slim
CHECK_TIMEOUT = 20

# Not copied into the sandbox: secrets, VCS data and caches.
SKIP_NAMES = IGNORED_NAMES | {".mypy_cache", ".ruff_cache", "node_modules", ".tox", ".nox"}

MAX_OUTPUT_CHARS = 4000  # what the model and the CLI get; the full output goes to the log

# pytest exit codes: https://docs.pytest.org/en/stable/reference/exit-codes.html
_EXIT_REASONS = {
    2: "pytest was interrupted (exit code 2), often because a test file failed to import",
    3: "pytest hit an internal error (exit code 3)",
    4: "pytest was called incorrectly (exit code 4)",
    5: "no tests were collected (exit code 5)",
    125: "docker could not start the container (exit code 125)",
    126: "the test command could not be run in the container (exit code 126)",
    127: "python was not found in the container (exit code 127)",
    137: "the container was killed (exit code 137), probably for using more than 512 MB of memory",
}


class SandboxError(Exception):
    """Docker is missing, not running, or the image could not be built."""


@dataclass
class TestFailure:
    __test__ = False  # not a pytest test class, despite the name

    name: str  # e.g. tests/test_calc.py::test_total
    message: str  # e.g. AssertionError: assert 3 == 4


@dataclass
class TestRun:
    __test__ = False  # not a pytest test class, despite the name

    command: str
    timeout: float
    status: str  # "passed", "failed", "no tests", "error" or "timeout"
    passed: int = 0
    failed: int = 0
    errors: int = 0  # tests that errored in setup or teardown
    failures: list[TestFailure] = field(default_factory=list)
    exit_code: int | None = None
    output: str = ""  # trimmed
    reason: str | None = None  # set when the run is not a clean pass or fail
    elapsed: float = 0.0

    @property
    def summary(self) -> str:
        text = f"{self.passed} passed, {self.failed} failed"
        return text + (f", {self.errors} errors" if self.errors else "")


# ---------------------------------------------------------------- parsing pytest output

_FAILED_LINE = re.compile(r"^FAILED (?P<rest>.+)$")
_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)\b")


def parse_failures(output: str) -> list[TestFailure]:
    """Read the short summary lines: 'FAILED path::test - message'."""
    failures = []
    for line in output.splitlines():
        match = _FAILED_LINE.match(line.strip())
        if not match:
            continue
        rest = match.group("rest")
        # Parametrized ids may contain " - ", so only split after the closing bracket.
        search_from = rest.find("]") + 1 if "[" in rest.split(" - ", 1)[0] else 0
        cut = rest.find(" - ", search_from)
        if cut == -1:
            failures.append(TestFailure(rest.strip(), ""))
        else:
            failures.append(TestFailure(rest[:cut].strip(), rest[cut + 3:].strip()))
    return failures


def parse_counts(output: str) -> dict[str, int]:
    """Counts from pytest's final summary line, e.g. '2 failed, 8 passed in 0.31s'."""
    for line in reversed(output.strip().splitlines()):
        if re.search(r"\bin \d+(\.\d+)?s\b", line) or line.strip().startswith("no tests ran"):
            counts: dict[str, int] = {}
            for number, word in _COUNT.findall(line):
                key = {"error": "errors", "warning": "warnings"}.get(word, word)
                counts[key] = int(number)
            return counts
    return {}


def classify(exit_code: int, counts: dict[str, int]) -> tuple[str, str | None]:
    """Map a pytest exit code to (status, reason)."""
    if exit_code == 0:
        if not counts.get("passed"):
            return "no tests", "pytest exited cleanly but no test passed"
        return "passed", None
    if exit_code == 1:
        return "failed", None
    if exit_code == 5:
        return "no tests", _EXIT_REASONS[5]
    return "error", _EXIT_REASONS.get(exit_code, f"unexpected exit code {exit_code}")


def trim_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the start and, mostly, the end (where pytest puts its summary)."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit // 4
    tail = limit - head
    skipped = len(text) - head - tail
    return f"{text[:head]}\n... [{skipped} characters trimmed] ...\n{text[-tail:]}"


# ---------------------------------------------------------------- docker


def _docker(args: list[str], timeout: float, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [DOCKER, *args], input=stdin, capture_output=True, text=True, timeout=timeout
    )


def check_docker() -> None:
    """Raise SandboxError unless the docker CLI exists and the daemon answers."""
    try:
        proc = _docker(["version", "--format", "{{.Server.Version}}"], CHECK_TIMEOUT)
    except FileNotFoundError as exc:
        raise SandboxError("Docker is not installed (the 'docker' command was not found)") from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxError("Docker did not respond; is Docker running?") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise SandboxError(f"Docker is not running ({detail[-1] if detail else 'no details'})")


def ensure_image() -> None:
    """Build the sandbox image if it does not exist yet. The build may use the network."""
    check_docker()
    try:
        if _docker(["image", "inspect", IMAGE], CHECK_TIMEOUT).returncode == 0:
            return
        log.info("Building Docker image %s from %s", IMAGE, DOCKERFILE)
        # Send only the Dockerfile on stdin: no build context, so no workspace files are uploaded.
        proc = _docker(["build", "-t", IMAGE, "-"], BUILD_TIMEOUT, stdin=DOCKERFILE.read_text())
    except subprocess.TimeoutExpired as exc:
        raise SandboxError(f"Building the {IMAGE} image timed out") from exc
    if proc.returncode != 0:
        log.error("docker build failed:\n%s", proc.stderr)
        raise SandboxError(f"Could not build the {IMAGE} image: {trim_output(proc.stderr, 500)}")
    log.info("Built Docker image %s", IMAGE)


def copy_workspace(ws: Workspace, dest: Path) -> None:
    """Copy the workspace, leaving out secrets, VCS data and caches.

    Symlinks are copied as links, never followed, so a link can't pull files from outside
    the workspace into the sandbox.
    """

    def ignore(folder: str, names: list[str]) -> set[str]:
        return {n for n in names if n in SKIP_NAMES or n.startswith(".env") or n.endswith(".pyc")}

    shutil.copytree(ws.root, dest, symlinks=True, ignore=ignore, dirs_exist_ok=True)


def docker_command(mount: Path, name: str) -> list[str]:
    command = [
        DOCKER, "run", "--rm",
        "--network", "none",
        "--memory", "512m",
        "--cpus", "1",
        "--pids-limit", "256",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--name", name,
    ]
    if hasattr(os, "getuid"):  # run as the current user, not root
        command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    command += ["-v", f"{mount}:/work", "-w", "/work", IMAGE, *PYTEST_ARGS]
    # No -e / --env-file: the container gets only the image's own environment.
    return command


def run_tests(ws: Workspace, timeout: float = 60) -> TestRun:
    """Run pytest for a disposable copy of the workspace in the sandbox. Never raises."""
    name = f"patchwork-test-{uuid.uuid4().hex[:12]}"
    result = TestRun(command="", timeout=timeout, status="error")
    start = time.perf_counter()
    temp = Path(tempfile.mkdtemp(prefix="patchwork-run-")).resolve()
    try:
        try:
            ensure_image()
        except SandboxError as exc:
            result.reason = str(exc)
            log.error("Sandbox unavailable: %s", exc)
            return result

        copy_workspace(ws, temp)
        command = docker_command(temp, name)
        result.command = shlex.join(command)
        log.info("Running tests in sandbox (timeout %ss): %s", timeout, result.command)
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _force_remove(name)
            partial = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            result.status = "timeout"
            result.reason = f"tests did not finish within {timeout:g} seconds; the container was removed"
            result.output = trim_output(partial)
            log.warning("Sandbox run timed out after %ss", timeout)
            return result

        output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr.strip() else "")
        log.debug("Sandbox output (exit %s):\n%s", proc.returncode, output)
        counts = parse_counts(proc.stdout or "")
        result.exit_code = proc.returncode
        result.status, result.reason = classify(proc.returncode, counts)
        result.passed = counts.get("passed", 0)
        result.failed = counts.get("failed", 0)
        result.errors = counts.get("errors", 0)
        result.failures = parse_failures(proc.stdout or "")
        result.output = trim_output(output)
        return result
    except Exception as exc:  # anything unexpected becomes an error result, never a crash
        log.exception("Sandbox run failed")
        result.status, result.reason = "error", f"sandbox failure: {exc}"
        return result
    finally:
        result.elapsed = time.perf_counter() - start
        shutil.rmtree(temp, ignore_errors=True)
        log.info(
            "Sandbox run end: status=%s %s exit=%s time=%.1fs%s",
            result.status, result.summary, result.exit_code, result.elapsed,
            f" reason={result.reason}" if result.reason else "",
        )


def _force_remove(name: str) -> None:
    try:
        _docker(["rm", "-f", name], CHECK_TIMEOUT)
        log.info("Removed timed-out container %s", name)
    except (OSError, subprocess.TimeoutExpired):
        log.exception("Could not remove container %s", name)
