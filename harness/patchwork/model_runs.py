"""Run the same request with several models, each on its own clean copy, then test every result.

Copies come from git archive, so each model starts from the same committed files. Acceptance tests
stay outside the copies until every model has finished; only then are they copied in and run.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .agent import AgentResult, EventHandler, run_agent
from .budget import BudgetGuard
from .llm import chat
from .sandbox import TestRun
from .workspace import Workspace, is_ignored_name

log = logging.getLogger(__name__)

GIT_TIMEOUT = 60
RESULTS_FILE = "results.md"
PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"

# (workspace, timeout, pytest paths; none means every test) -> result
Runner = Callable[..., TestRun]


class SetupError(Exception):
    """The comparison can't start: bad revision, request, acceptance folder or models."""


@dataclass
class ModelRun:
    model: str
    folder: Path
    agent: AgentResult | None = None  # None when the run crashed or never started
    crash: str = ""
    elapsed: float = 0.0
    visible: str = ERROR  # "7/7", "FAILED 5/7" or "ERROR"
    acceptance: str = ERROR  # PASS, FAIL or ERROR
    reasons: list[str] = field(default_factory=list)  # why something is not a clean pass

    @property
    def stop_reason(self) -> str:
        return self.agent.stop_reason if self.agent else f"crashed: {self.crash}"


# ---------------------------------------------------------------- preparing


def _git(args: list[str], cwd: Path) -> bytes:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=GIT_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError(f"Could not run git: {exc}") from exc
    if proc.returncode != 0:
        raise SetupError(proc.stderr.decode(errors="replace").strip() or f"git {args[0]} failed")
    return proc.stdout


def resolve_tree(source: Path, revision: str) -> tuple[Path, str, str]:
    """(repository folder, commit sha, tree to archive) for the source folder at a revision."""
    top = Path(_git(["rev-parse", "--show-toplevel"], source).decode().strip())
    prefix = _git(["rev-parse", "--show-prefix"], source).decode().strip().rstrip("/")
    try:
        sha = _git(["rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"], top).decode().strip()
    except SetupError as exc:
        raise SetupError(f"Unknown git revision {revision!r}: {exc}") from exc
    tree = f"{sha}:{prefix}"
    try:
        _git(["cat-file", "-e", tree], top)
    except SetupError as exc:
        raise SetupError(f"Folder {prefix} does not exist at revision {revision!r}") from exc
    return top, sha, tree


def export_tree(top: Path, tree: str, dest: Path) -> None:
    """A clean copy of the committed files (git archive: no untracked files, no history)."""
    data = _git(["archive", "--format=tar", tree], top)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def safe_name(model: str) -> str:
    """A folder name for a model ID: 'vendor/name:free' -> 'vendor__name_free'."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", model.replace("/", "__")).lstrip(".")
    return name or "model"


def folder_names(models: list[str]) -> list[str]:
    """One distinct folder name per model (also on file systems that ignore case)."""
    names: list[str] = []
    for model in models:
        base = name = safe_name(model)
        n = 2
        while name.lower() in [x.lower() for x in names]:
            name, n = f"{base}-{n}", n + 1
        names.append(name)
    return names


def _keep_previous(folder: Path) -> None:
    """Results are never deleted: an earlier run's folder is renamed."""
    if not os.path.lexists(folder):
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target, n = folder.with_name(f"{folder.name}.old-{stamp}"), 2
    while os.path.lexists(target):
        target, n = folder.with_name(f"{folder.name}.old-{stamp}-{n}"), n + 1
    folder.rename(target)
    log.info("Kept the previous result as %s", target)


def check_acceptance(acceptance: Path, source: Path) -> None:
    if not acceptance.is_dir():
        raise SetupError(f"Acceptance folder not found: {acceptance}")
    if acceptance.resolve().is_relative_to(source.resolve()):
        raise SetupError(f"The acceptance folder must be outside the workspace, or the model could read it: {acceptance}")
    if not any(p.is_file() for pattern in ("test_*.py", "*_test.py") for p in acceptance.rglob(pattern)):
        raise SetupError(f"No test files (test_*.py or *_test.py) in {acceptance}")


# ---------------------------------------------------------------- running


def run_models(
    source: Path,
    revision: str,
    request: str,
    models: list[str],
    acceptance: Path,
    out_root: Path,
    test_runner: Runner,
    max_calls: int = 12,
    test_timeout: float = 60,
    chat_fn=chat,
    on_start: Callable[[str, Path], None] | None = None,
    make_event_handler: Callable[[], EventHandler] | None = None,
    budget: BudgetGuard | None = None,
) -> tuple[str, list[ModelRun]]:
    """Run every model, then test every saved version. Returns (commit sha, one ModelRun per model)."""
    if len(set(models)) != len(models):
        raise SetupError("The models must be different")
    if not request.strip():
        raise SetupError("The request is empty")
    check_acceptance(acceptance, source)
    top, sha, tree = resolve_tree(source, revision)

    runs = [ModelRun(m, out_root / name) for m, name in zip(models, folder_names(models))]
    for run in runs:
        if on_start:
            on_start(run.model, run.folder)
        _run_one(run, top, tree, request, max_calls, test_timeout, chat_fn, test_runner, make_event_handler, budget)

    # Only now, with every model finished, do the acceptance tests enter any copy.
    for run in runs:
        _test_visible(run, test_runner, test_timeout)
        _test_acceptance(run, acceptance, test_runner, test_timeout)
        log.info(
            "Model run %s: visible=%s acceptance=%s stop=%s reasons=%s",
            run.model, run.visible, run.acceptance, run.stop_reason, run.reasons,
        )
    return sha, runs


def _run_one(run, top, tree, request, max_calls, test_timeout, chat_fn, test_runner, make_event_handler, budget) -> None:
    start = time.perf_counter()
    try:
        _keep_previous(run.folder)
        export_tree(top, tree, run.folder)
        run.agent = run_agent(
            Workspace(run.folder), run.model, request, max_calls, lambda diff: True, chat_fn=chat_fn,
            on_event=make_event_handler() if make_event_handler else None,
            test_timeout=test_timeout, test_runner=test_runner, budget=budget,
        )
        if run.agent.stop_reason != "done":
            run.reasons.append(f"run: {run.agent.stop_reason}")
        if run.agent.verification_status == "failed":
            run.reasons.append(f"run: {run.agent.verification}")
    except Exception as exc:  # one model's crash must not lose the other's result
        log.exception("The run with %s crashed", run.model)
        run.crash = f"{type(exc).__name__}: {exc}"
        run.reasons.append(f"run crashed: {run.crash}")
    run.elapsed = run.agent.usage.elapsed if run.agent else time.perf_counter() - start


def _run_tests(run: ModelRun, label: str, test_runner: Runner, timeout: float, *paths: str) -> TestRun:
    try:
        result = test_runner(Workspace(run.folder), timeout, *paths)
    except Exception as exc:  # a version that can't be tested is a failure, not the end of the comparison
        log.exception("%s for %s could not run", label, run.model)
        result = TestRun(command="", timeout=timeout, status="error", reason=str(exc))
    if result.status == "failed":
        first = result.failures[0] if result.failures else None
        detail = f" ({first.name}: {first.message})" if first else ""
        run.reasons.append(f"{label}: {result.summary}{detail}")
    elif result.status != "passed":
        run.reasons.append(f"{label}: {result.reason or result.status}")
    return result


def _test_visible(run: ModelRun, test_runner: Runner, timeout: float) -> None:
    result = _run_tests(run, "visible tests", test_runner, timeout)
    count = f"{result.passed}/{result.passed + result.failed + result.errors}"
    if result.status == "passed":
        run.visible = count
    else:
        run.visible = f"FAILED {count}" if result.status == "failed" else ERROR


def _test_acceptance(run: ModelRun, acceptance: Path, test_runner: Runner, timeout: float) -> None:
    if not run.folder.is_dir():
        run.reasons.append("acceptance: there is no saved version to test")
        return
    name, n = "acceptance", 2
    while os.path.lexists(run.folder / name):  # the model may have made a folder with this name
        name, n = f"acceptance_{n}", n + 1
    try:
        shutil.copytree(
            acceptance, run.folder / name, ignore=lambda _dir, names: {x for x in names if is_ignored_name(x)}
        )
    except (OSError, shutil.Error) as exc:
        run.reasons.append(f"acceptance: could not copy the tests ({exc})")
        return
    result = _run_tests(run, "acceptance", test_runner, timeout, name)
    run.acceptance = {"passed": PASS, "failed": FAIL}.get(result.status, ERROR)


# ---------------------------------------------------------------- reporting

COLUMNS = (
    "model", "visible tests", "acceptance", "model calls", "stop reason", "elapsed", "input tokens",
    "output tokens", "cost",
)


def _one_line(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _show(value, fmt: str = "{}") -> str:
    return "unavailable" if value is None else fmt.format(value)


def row_cells(run: ModelRun) -> list[str]:
    usage = run.agent.usage if run.agent else None
    # With no answered call the totals are still 0, which is not a measurement.
    measured = usage if usage and usage.calls else None
    return [
        run.model, run.visible, run.acceptance, _show(run.agent.calls if run.agent else None),
        _one_line(run.stop_reason, 80), f"{run.elapsed:.1f}s",
        _show(measured and measured.input_tokens), _show(measured and measured.output_tokens),
        _show(measured and measured.cost, "${:.5f}"),
    ]


def format_table(runs: list[ModelRun]) -> str:
    rows = [list(COLUMNS), *(row_cells(r) for r in runs)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    return "\n".join([lines[0], "-" * len(lines[0]), *lines[1:]])


def results_markdown(runs: list[ModelRun], revision: str, sha: str, request: str, max_calls: int) -> str:
    def cell(text: str) -> str:
        return text.replace("\\", "\\\\").replace("|", "\\|")

    lines = [
        "# Model comparison", "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Revision: {revision} ({sha[:12]})",
        f"- Call limit: {max_calls}",
        f"- Request: {' '.join(request.split())}", "",
        "| " + " | ".join(COLUMNS) + " |", "|" + " --- |" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(cell(c) for c in row_cells(r)) + " |" for r in runs]
    lines += ["", "## Saved versions", ""]
    lines += [f"- {r.model}: `{r.folder.name}/`" for r in runs]
    if any(r.reasons for r in runs):
        lines += ["", "## Reasons", ""]
        lines += [f"- {r.model}: {_one_line(reason)}" for r in runs for reason in r.reasons]
    return "\n".join(lines) + "\n"
