"""Milestone 2 experiment: the same change as a whole-file reply and as a diff."""

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .edits import EDIT_MODES, Proposal, StaleFileError, apply_proposal, propose_edit
from .llm import chat
from .patching import PatchError
from .workspace import Workspace, WorkspaceError, is_ignored_name

log = logging.getLogger(__name__)

TEST_TIMEOUT = 30  # seconds


@dataclass
class TestResult:
    status: str  # PASS, FAIL, TIMEOUT, ERROR, or "not run"
    detail: str = ""


@dataclass
class Row:
    mode: str
    edit: str  # "applied" or "FAILED"
    edit_detail: str
    test: TestResult
    proposal: Proposal
    folder: Path


def run_test(folder: Path, command: str, expect: str | None) -> TestResult:
    """Run the user's check command in a copy of the workspace.

    Passes when the command exits with 0 and (if given) its output contains `expect`.
    """
    try:
        proc = subprocess.run(
            command, shell=True, cwd=folder, capture_output=True, text=True, timeout=TEST_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return TestResult("TIMEOUT", f"no result after {TEST_TIMEOUT}s")
    except OSError as exc:
        return TestResult("ERROR", str(exc))

    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        return TestResult("FAIL", f"exit code {proc.returncode}: {output[-200:]}")
    if expect is not None and expect not in proc.stdout:
        return TestResult("FAIL", f"expected {expect!r}, got {proc.stdout.strip()[-200:]!r}")
    return TestResult("PASS", proc.stdout.strip()[-200:])


def run_comparison(
    ws: Workspace,
    model: str,
    request: str,
    path: str,
    out_root: Path,
    test_command: str | None = None,
    expect: str | None = None,
    max_attempts: int = 2,
    chat_fn=chat,
) -> list[Row]:
    """Copy the workspace twice and request the same change in each edit mode."""
    if out_root.resolve().is_relative_to(ws.root):
        raise ValueError("The comparison folder must be outside the workspace")
    if out_root.exists():
        shutil.rmtree(out_root)
    rows = []
    for mode in ("whole", "diff"):
        assert mode in EDIT_MODES
        folder = out_root / mode
        shutil.copytree(ws.root, folder, ignore=lambda _dir, names: {n for n in names if is_ignored_name(n)})
        copy_ws = Workspace(folder)

        proposal = propose_edit(copy_ws, model, request, path, mode, max_attempts, chat_fn=chat_fn)
        edit, detail = "FAILED", proposal.error or ""
        if proposal.ok:
            try:
                method = apply_proposal(copy_ws, proposal)
                edit, detail = "applied", f"applied with {method}"
            except (PatchError, StaleFileError, WorkspaceError) as exc:
                detail = str(exc)
        log.info("compare %s: edit=%s %s", mode, edit, detail)

        test = run_test(folder, test_command, expect) if test_command else TestResult("not run")
        rows.append(Row(mode, edit, detail, test, proposal, folder))
    return rows
