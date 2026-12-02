"""Patchwork command-line interface."""

import logging
import math
import sys
import time
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv

from . import __version__, sandbox, ui
from .agent import AgentEvent, AgentResult, run_agent
from .budget import BudgetGuard, Ledger, LedgerError, Total, money
from .compare import run_comparison
from .edits import EDIT_MODES, StaleFileError, apply_proposal, propose_edit
from .llm import ModelError, chat
from .lookup_eval import QuestionsError, load_questions, run_lookup_eval
from .model_runs import COLUMNS, RESULTS_FILE, row_cells, SetupError, check_acceptance, format_table, resolve_tree, results_markdown, run_models
from .models import UNKNOWN, check_model
from .patching import PatchError, apply_patch, patch_files
from .sandbox import SandboxError, TestRun
from .semantic import get_index
from .tools import search_hit_count
from .tracing import init_tracing
from .whole_file import ReplyFormatError, build_messages, parse_reply
from .workspace import Workspace, WorkspaceError

# Load .env before Typer reads options, so envvar defaults like PATCHWORK_MODEL work.
load_dotenv(find_dotenv(usecwd=True))

STATE_DIR = Path(".patchwork")  # local state: log file, comparison copies (git-ignored)
LOG_FILE = STATE_DIR / "patchwork.log"

log = logging.getLogger("patchwork")

app = typer.Typer(
    help="Patchwork - a terminal coding agent that writes and edits code in a workspace folder.",
    add_completion=False,
)

BANNER = """
+------------------------------------------+
|  PATCHWORK  -  your terminal coding agent|
+------------------------------------------+"""

WorkspaceOpt = typer.Option(Path("demo"), "--workspace", "-w", help="Folder the model may read and change.")
RUN_MODES = ("agent",) + EDIT_MODES

ModelOpt = typer.Option(None, "--model", "-m", envvar="PATCHWORK_MODEL", help="OpenRouter model ID.")


def _valid_budget(value: float | None) -> float | None:
    if value is not None and (not math.isfinite(value) or value < 0):
        raise typer.BadParameter("must be zero or a positive number")
    return value


BudgetOpt = typer.Option(
    None, "--budget", metavar="USD", callback=_valid_budget,
    help="Stop before a model call that could take this command's spending over USD. Default: no limit.",
)


def setup_logging(verbose: bool) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(LOG_FILE, encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    # httpx logs request URLs at INFO; keep our log focused on Patchwork.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Also print log messages to the terminal."),
    plain: bool = typer.Option(False, "--plain", help="Plain text output, also on a terminal (no colors panels or spinners)."),
) -> None:
    """Patchwork - your own coding harness. Logs go to .patchwork/patchwork.log."""
    ui.setup(plain)
    setup_logging(verbose)
    init_tracing()


def _open_workspace(workspace: Path) -> Workspace:
    try:
        return Workspace(workspace)
    except WorkspaceError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1)


# ---------------------------------------------------------------- model selection


def _model_works(model: str, need_tools: bool = True) -> bool:
    """Check a model and print why when it can't be used. An unreadable model list only warns."""
    check = check_model(model, need_tools)
    if check.rejected:
        typer.secho(check.reason, fg=typer.colors.RED)
    elif check.status == UNKNOWN:
        typer.secho(f"{check.reason} Continuing without the check.", fg=typer.colors.YELLOW)
    return not check.rejected


def _choose_model(model: str | None, need_tools: bool = True) -> str:
    """Ask for model IDs until one passes the check."""
    model = (model or "").strip() or typer.prompt("OpenRouter model ID").strip()
    while not _model_works(model, need_tools):
        model = typer.prompt("Another OpenRouter model ID").strip()
    return model


def _switch_model(current: str, wanted: str, need_tools: bool) -> str:
    """The /model command: the new model, or the current one when the user gives up."""
    if not wanted:
        typer.echo(f"Current model: {current}. Use /model <id> to switch.\n")
        return current
    while not _model_works(wanted, need_tools):
        try:
            wanted = input(f"Another model ID (Enter keeps {current}): ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            wanted = ""
        if not wanted:
            typer.echo(f"Keeping {current}.\n")
            return current
    log.info("Model switched: %s -> %s", current, wanted)
    typer.secho(f"Model: {wanted}\n", fg=typer.colors.GREEN)
    return wanted


# ---------------------------------------------------------------- run


@app.command()
def run(
    workspace: Path = WorkspaceOpt,
    model: str = ModelOpt,
    edit_mode: str = typer.Option(
        "agent", "--edit-mode", "-e",
        help="agent (the model reads and patches files with tools), diff or whole (single file).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Apply edits without asking (automatic edits)."),
    max_attempts: int = typer.Option(2, "--max-attempts", help="diff/whole: model calls allowed per edit, including retries."),
    max_calls: int = typer.Option(8, "--max-calls", min=1, help="agent: model calls allowed per request."),
    test_timeout: float = typer.Option(60, "--test-timeout", min=1, help="agent: seconds a sandboxed test run may take."),
    budget: float = BudgetOpt,
) -> None:
    """Start an interactive session: type a request, Patchwork writes or edits the code."""
    if edit_mode not in RUN_MODES:
        typer.secho(f"--edit-mode must be one of {RUN_MODES}", fg=typer.colors.RED)
        raise typer.Exit(1)
    ws = _open_workspace(workspace)
    need_tools = edit_mode == "agent"  # diff and whole mode send plain messages
    model = _choose_model(model, need_tools)

    guard = BudgetGuard(budget)
    hint = "Type a request, /model <id> to switch models, /budget to see your spending, or 'exit' to quit."
    if ui.fancy:
        limits = (
            [("max calls", str(max_calls)), ("test timeout", f"{test_timeout:g}s")] if edit_mode == "agent"
            else [("max attempts", str(max_attempts))]
        )
        ui.banner(__version__, [
            ("model", model), ("edit mode", edit_mode), *limits, ("workspace", str(ws.root)),
            ("edits", "automatic" if yes else "ask before applying"), ("budget", _budget_text(budget)),
            ("log", str(LOG_FILE)),
        ], hint)
    else:
        _plain_banner(model, edit_mode, max_calls, test_timeout, max_attempts, ws, yes, budget, hint)
    _session(ws, model, need_tools, edit_mode, max_calls, yes, test_timeout, max_attempts, guard)


def _session_start_log(model, edit_mode, max_calls, test_timeout, ws) -> None:
    log.info(
        "Session start: model=%s mode=%s max_calls=%d test_timeout=%gs workspace=%s",
        model, edit_mode, max_calls, test_timeout, ws.root,
    )


def _session(ws, model, need_tools, edit_mode, max_calls, yes, test_timeout, max_attempts, guard) -> None:
    _session_start_log(model, edit_mode, max_calls, test_timeout, ws)
    current_path = _find_current_file(ws)
    if current_path:
        typer.echo(f"Current file: {current_path}\n")

    while True:
        try:
            request = input(f"patchwork [{model}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if request.lower() in {"exit", "quit"}:
            break
        if not request:
            continue
        command, *rest = request.split(maxsplit=1)
        if command == "/model":
            model = _switch_model(model, rest[0].strip() if rest else "", need_tools)
            continue
        if command == "/budget":
            if status := guard.status():
                typer.echo(f"This session: {status}")
            _print_spending()
            continue
        log.info("Request: %s", request)
        if edit_mode == "agent":
            if not ws.source_files():
                current_path = _create_file(ws, model, request, guard)
            else:
                _run_agent_request(ws, model, request, max_calls, yes, test_timeout, guard)
        elif current_path is None:
            current_path = _create_file(ws, model, request, guard)
        else:
            _edit_file(ws, model, request, current_path, edit_mode, yes, max_attempts, guard)
        _print_budget_warnings(guard)


def _plain_banner(model, edit_mode, max_calls, test_timeout, max_attempts, ws, yes, budget, hint) -> None:
    typer.secho(BANNER, fg=typer.colors.CYAN)
    if edit_mode == "agent":
        limit = f"max calls: {max_calls} | test timeout: {test_timeout:g}s"
    else:
        limit = f"max attempts: {max_attempts}"
    typer.echo(f"Patchwork v{__version__} | model: {model} | edit mode: {edit_mode} | {limit} | workspace: {ws.root}")
    typer.echo(f"Edits: {'automatic' if yes else 'ask before applying'} | log: {LOG_FILE} | budget: {_budget_text(budget)}")
    typer.echo(f"{hint}\n")


def _find_current_file(ws: Workspace) -> str | None:
    files = ws.source_files()
    return files[0] if len(files) == 1 else None


def _budget_text(limit: float | None) -> str:
    return "no limit" if limit is None else money(limit)


def _budget_suffix(guard: BudgetGuard) -> str:
    """The end of a summary line; empty without a limit."""
    status = guard.status()
    return f" | {status}" if status else ""


def _print_budget_warnings(guard: BudgetGuard) -> None:
    if (warning := guard.warning()) and ui.fancy:
        ui.warning(warning)
        ui.print()
    elif warning:
        typer.secho(f"{warning}\n", fg=typer.colors.YELLOW)
    if guard.ledger_error:
        typer.secho(f"Usage was not saved: {guard.ledger_error}\n", fg=typer.colors.YELLOW)
        guard.ledger_error = None


def _create_file(ws: Workspace, model: str, request: str, guard: BudgetGuard) -> str | None:
    """First request: the model writes the whole file."""
    if not ui.fancy:
        typer.echo("Thinking...")
    try:
        with ui.spinner("Thinking…"):
            result = guard.wrap(chat)(build_messages(request, None, None), model)
        path, content = parse_reply(result.content)
        written = ws.write(path, content)
    except (ModelError, ReplyFormatError, WorkspaceError) as exc:
        log.exception("Create request failed")
        typer.secho(f"Failed: {exc}. No files were changed.{_budget_suffix(guard)}", fg=typer.colors.RED)
        return None
    typer.secho(f"Created {ws.relative(written)} ({len(content.splitlines())} lines)", fg=typer.colors.GREEN)
    typer.echo(
        f"  model calls: 1 | input tokens: {_show(result.prompt_tokens)} | output tokens: "
        f"{_show(result.completion_tokens)} (reasoning: {_show(result.reasoning_tokens)}) | time: {result.elapsed:.1f}s | cost: {_show(result.cost, '${:.5f}')}{_budget_suffix(guard)}\n"
    )
    return path


def _edit_file(ws, model, request, path, mode, yes, max_attempts, guard: BudgetGuard) -> None:
    if not ui.fancy:
        typer.echo(f"Thinking... ({mode} mode)")
    with ui.spinner(f"Thinking… ({mode} mode)"):
        proposal = propose_edit(ws, model, request, path, mode, max_attempts, chat_fn=guard.wrap(chat))
    typer.echo(_format_usage(proposal.usage) + _budget_suffix(guard))
    if not proposal.ok:
        typer.secho(f"Edit failed: {proposal.error}. No files were changed.", fg=typer.colors.RED)
        return

    typer.echo()
    print_diff(proposal.preview())
    if not yes and not typer.confirm("Apply this change?", default=True):
        typer.echo("Skipped. No files were changed.\n")
        log.info("User rejected the edit")
        return
    try:
        method = apply_proposal(ws, proposal)
    except (PatchError, StaleFileError, WorkspaceError) as exc:
        log.exception("Applying the edit failed")
        typer.secho(f"Not applied: {exc}. No files were changed.", fg=typer.colors.RED)
        return
    typer.secho(f"Updated {path} ({method})\n", fg=typer.colors.GREEN)


def _run_agent_request(
    ws: Workspace, model: str, request: str, max_calls: int, yes: bool, test_timeout: float, guard: BudgetGuard
) -> AgentResult | None:
    """Later requests in agent mode: the model reads and patches files with tools."""

    printer = EventPrinter(test_timeout)

    def approve(diff: str) -> bool:
        if not ui.fancy:
            typer.echo()
        print_diff(diff)
        if yes:
            printer.spinner.start("Applying the edit and running the tests…")
            return True
        try:
            accepted = typer.confirm("Apply this change?", default=True)
        except typer.Abort:  # Ctrl-C / EOF at the prompt counts as "no"
            typer.echo()
            accepted = False
        if not accepted:
            log.info("User declined an agent edit")
        else:
            printer.spinner.start("Applying the edit and running the tests…")
        return accepted

    try:
        result = run_agent(
            ws, model, request, max_calls, approve,
            chat_fn=chat, on_event=printer, test_timeout=test_timeout,
            budget=guard,
        )
    except KeyboardInterrupt:
        printer.close()
        log.warning("Agent run interrupted by the user")
        typer.secho(f"\nInterrupted. Edits already applied stay applied.{_budget_suffix(guard)}\n", fg=typer.colors.YELLOW)
        return None
    finally:
        printer.close()
    if ui.fancy:
        _fancy_agent_summary(result, model, guard)
        return result
    if result.final_text:
        typer.echo(f"\n{result.final_text.strip()}")
    typer.secho(result.verification, fg=VERIFICATION_COLORS.get(result.verification_status), bold=True)
    typer.secho(
        _format_agent_summary(result) + _budget_suffix(guard),
        fg=typer.colors.GREEN if result.stop_reason == "done" else typer.colors.YELLOW,
    )
    typer.echo()
    return result


def _fancy_agent_summary(result: AgentResult, model: str, guard: BudgetGuard) -> None:
    ui.print()
    if result.final_text:
        ui.result_panel(result.final_text)
    if guard.limit is None:
        budget, warn = f"{money(guard.spent)} spent · no limit", False
    else:
        budget, warn = guard.status().removeprefix("budget: "), guard.share > 0.8
    ui.status_line(
        model, f"{result.calls}/{result.max_calls}", result.verification, result.verification_status, budget, warn
    )
    u = result.usage
    ui.details(
        f"stopped: {result.stop_reason} · tokens in {_show(u.input_tokens)} / out {_show(u.output_tokens)} "
        f"(reasoning {_show(u.reasoning_tokens)}) · {u.elapsed:.1f}s · cost {_show(u.cost, '${:.5f}')}",
        "dim" if result.stop_reason == "done" else "yellow",
    )
    ui.print()


VERIFICATION_COLORS = {
    "verified": typer.colors.GREEN,
    "tests failing": typer.colors.RED,
    "failed": typer.colors.RED,
    "unverified": typer.colors.YELLOW,
    "no edits": None,
}


class EventPrinter:
    """Prints each agent step live."""

    def __init__(self, test_timeout: float = 60):
        self.test_timeout = test_timeout
        self.spinner = ui.Spinner()
        self.described = ""  # fancy: the arguments of the running tool, shown on its result line
        self.shown_run: TestRun | None = None  # fancy: run_tests' result, shown after its line
        self.test_run_shown = False  # run_tests printed its full result; skip its ✓/✗ line
        self.pending_test_run: TestRun | None = None  # automatic run after an edit: print after "✓ Patch applied"

    def close(self) -> None:
        self.spinner.stop()

    def __call__(self, event: AgentEvent) -> None:
        if ui.fancy:
            self._fancy(event)
            return
        if event.kind == "model_call":
            typer.secho(f"Thinking... (model call {event.call_number})", dim=True)
        elif event.kind == "tool_call":
            self.test_run_shown = False
            if event.name == "run_tests":
                described = f"(sandbox, timeout {self.test_timeout:g}s)"
            else:
                described = _describe_args(event.name, event.args)
            typer.secho(f"→ {event.name} {described}".rstrip(), fg=typer.colors.CYAN)
        elif event.kind == "test_run" and event.test_run is not None:
            if event.name == "apply_diff":
                self.pending_test_run = event.test_run
            else:
                print_test_run(event.test_run)
                self.test_run_shown = True
        elif event.kind == "tool_result":
            if event.name == "run_tests" and self.test_run_shown:
                return
            if event.ok:
                typer.secho(f"  ✓ {_describe_result(event.name, event.output)}", fg=typer.colors.GREEN)
            else:
                typer.secho(f"  ✗ {_shorten(event.output.removeprefix('Error: '), 300)}", fg=typer.colors.RED)
            if self.pending_test_run is not None:
                typer.secho("  Tests after this edit:", dim=True)
                print_test_run(self.pending_test_run)
                self.pending_test_run = None

    def _fancy(self, event: AgentEvent) -> None:
        self.spinner.stop()
        if event.kind == "model_call":
            self.spinner.start(f"Thinking… (model call {event.call_number})")
        elif event.kind == "tool_call":
            if event.name == "run_tests":
                self.described = f"sandbox, timeout {self.test_timeout:g}s"
                self.spinner.start("Running the tests in the sandbox…")
            else:
                self.described = _describe_args(event.name, event.args)
        elif event.kind == "test_run" and event.test_run is not None:
            if event.name == "apply_diff":
                self.pending_test_run = event.test_run
            else:
                self.shown_run = event.test_run
        elif event.kind == "tool_result":
            if event.ok:
                result = _describe_result(event.name, event.output)
                if event.name == "run_tests" and self.shown_run is not None:
                    result = self.shown_run.summary
            else:
                result = event.output.removeprefix("Error: ")
            ui.tool_line(event.ok, event.name, self.described, result)
            if self.shown_run is not None:  # run_tests: its line already has the summary
                print_test_run(self.shown_run, show_summary=False)
            if self.pending_test_run is not None:
                print_test_run(self.pending_test_run)
            self.shown_run = self.pending_test_run = None


def print_test_run(run: TestRun, show_summary: bool = True) -> None:
    """The command, 'N passed, M failed', then each failing test and its message."""
    if ui.fancy:
        detail = "" if run.status in ("passed", "failed") else f"{run.status}: {run.reason}"
        failures = [(f.name, _shorten(f.message, 200)) for f in run.failures]
        ui.test_run(run.summary, run.status, detail, run.elapsed, failures, run.command, show_summary)
        return
    if run.command:
        typer.secho(f"  $ {run.command}", dim=True)
    colors = {"passed": typer.colors.GREEN, "failed": typer.colors.RED}
    status = "" if run.status in ("passed", "failed") else f" ({run.status}: {run.reason})"
    typer.secho(f"  {run.summary}{status} [{run.elapsed:.1f}s]", fg=colors.get(run.status, typer.colors.YELLOW))
    for failure in run.failures:
        message = f": {_shorten(failure.message, 200)}" if failure.message else ""
        typer.secho(f"    ✗ {failure.name}{message}", fg=typer.colors.RED)


def _shorten(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _describe_args(name: str, args) -> str:
    """One short line for a tool call: the path for read_file, files and line counts for apply_diff."""
    if isinstance(args, dict):
        path = args.get("path") if isinstance(args.get("path"), str) and args["path"].strip() else None
        if name == "read_file" and path:
            return _shorten(path, 60)
        if name == "list_files":
            return _shorten(path or ".", 60)
        if name == "read_lines" and path:
            return f"{_shorten(path, 60)}:{args.get('start')}-{args.get('end')}"
        if name == "search" and isinstance(args.get("pattern"), str):
            described = repr(_shorten(args["pattern"], 50))
            if args.get("regex") is True:
                described += " (regex)"
            if path and path != ".":
                described += f" in {_shorten(path, 40)}"
            return described
        if name == "semantic_search" and isinstance(args.get("query"), str):
            return repr(_shorten(args["query"], 60))
        if name == "apply_diff" and isinstance(args.get("diff"), str):
            diff = args["diff"]
            try:
                files = ", ".join(patch_files(diff))
            except PatchError:
                files = "(no file headers)"
            lines = diff.splitlines()
            added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
            removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
            return f"{_shorten(files, 60)} (+{added} -{removed})"
    return _shorten(str(args), 60)


def _describe_result(name: str, output: str) -> str:
    if name == "apply_diff":
        return _shorten(output.splitlines()[0])  # the test summary is printed separately
    if name == "read_file":
        count = len(output.splitlines())
        return f"{count} line{'s' if count != 1 else ''}"
    if name == "read_lines":
        return _shorten(output.splitlines()[-1].strip("()"))  # e.g. "lines 10-20 of 155 in calc.py"
    if name == "list_files":
        if output.startswith("No files"):
            return "0 files"
        count = sum(1 for line in output.splitlines() if not line.startswith("("))
        return f"{count} file{'s' if count != 1 else ''}"
    if name == "semantic_search":
        count = 0 if output.startswith("No Python") else len(output.splitlines())
        return f"{count} result{'s' if count != 1 else ''}"
    if name == "search":
        count = search_hit_count(output)
        return f"{count} hit{'s' if count != 1 else ''}"
    return _shorten(output)


def _format_agent_summary(result: AgentResult) -> str:
    u = result.usage
    return (
        f"Stopped: {result.stop_reason} | model calls: {result.calls}/{result.max_calls} | "
        f"input tokens: {_show(u.input_tokens)} | output tokens: {_show(u.output_tokens)} "
        f"(reasoning: {_show(u.reasoning_tokens)}) | time: {u.elapsed:.1f}s | cost: {_show(u.cost, '${:.5f}')}"
    )


# ---------------------------------------------------------------- apply


@app.command("apply")
def apply_cmd(
    patch_file: Path = typer.Argument(..., help="A unified diff file to apply to the workspace."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Apply a diff through the same safety checks the model's diffs go through."""
    ws = _open_workspace(workspace)
    patch = patch_file.read_text(encoding="utf-8")
    print_diff(patch)
    try:
        method = apply_patch(ws, patch)
    except PatchError as exc:
        log.exception("Manual patch rejected")
        typer.secho(f"Rejected: {exc}. No files were changed.", fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.secho(f"Applied ({method})", fg=typer.colors.GREEN)


# ---------------------------------------------------------------- semantic


@app.command()
def semantic(
    query: str = typer.Argument(..., help="What to look for, in plain words."),
    workspace: Path = WorkspaceOpt,
    k: int = typer.Option(5, "--top", "-k", min=1, help="Number of results."),
) -> None:
    """Find Python code by meaning with a local embedding model (index kept in .patchwork/index)."""
    ws = _open_workspace(workspace)
    index = get_index(ws)
    start = time.perf_counter()
    try:
        results = index.search(query, k=k)
    except Exception as exc:
        log.exception("Semantic search failed")
        typer.secho(f"Semantic search failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)
    total = time.perf_counter() - start
    stats = index.last_refresh
    indexing = stats.elapsed if stats and stats.updated else 0.0  # an up-to-date check counts as lookup

    if not results:
        typer.echo("No Python code found in the workspace.")
    for r in results:
        typer.echo(f"{r.path}:{r.start}-{r.end}  {typer.style(r.name, bold=True)}  ({r.score:.2f})")
    typer.echo()
    if stats and stats.updated:
        what = "built" if stats.rebuilt else (
            f"{len(stats.added)} added, {len(stats.changed)} changed, {len(stats.removed)} removed"
        )
        typer.secho(
            f"Indexing: {indexing:.2f}s ({what}; {stats.chunks_embedded} chunks embedded, "
            f"{stats.total_chunks} in total)", dim=True,
        )
    typer.secho(f"Lookup: {total - indexing:.2f}s", dim=True)


# ---------------------------------------------------------------- lookup-eval


@app.command("lookup-eval")
def lookup_eval(
    questions_file: Path = typer.Argument(..., help="JSON file with the questions and their marked answers."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Compare grep and semantic search on the same questions and the same program files."""
    ws = _open_workspace(workspace)
    try:
        questions = load_questions(questions_file)
    except QuestionsError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1)
    try:
        report = run_lookup_eval(get_index(ws), questions)
    except Exception as exc:  # e.g. the model could not be downloaded or loaded
        log.exception("Lookup evaluation failed")
        typer.secho(f"Lookup evaluation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)

    if ui.fancy:
        _fancy_lookup_report(report)
        return
    typer.echo(
        f"Indexing: {report.index_time:.2f}s ({report.index_note}) | model warm-up: {report.warmup_time:.2f}s | "
        "neither is part of the lookup times"
    )
    for q in report.questions:
        typer.secho(f"\n{q.question.id}. [{q.question.kind}] {q.question.question}", bold=True)
        if q.unknown_answers:
            typer.secho(f"   warning: no such chunk: {', '.join(q.unknown_answers)}", fg=typer.colors.YELLOW)
        typer.echo(f"   grep terms: {', '.join(repr(t) for t in q.question.grep_terms)}")
        typer.echo(f"   semantic query: {q.question.semantic_query!r}")
        for method in q.methods:
            verdict = "hit" if method.hit else "miss"
            typer.secho(
                f"   {method.method}: {verdict} ({method.seconds * 1000:.2f} ms)",
                fg=typer.colors.GREEN if method.hit else typer.colors.RED,
            )
            for rank, found in enumerate(method.found, start=1):
                mark = "✓" if found.correct else " "
                typer.echo(f"     {mark} {rank}. {found.name}  {found.path}:{found.start}-{found.end}")
            if not method.found:
                typer.echo("       (nothing found)")

    typer.echo()
    header = f"{'method':<10} {'hits':>6} {'avg lookup (ms)':>16}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in report.summary():
        typer.echo(f"{row.method:<10} {f'{row.hits}/{row.total}':>6} {row.avg_ms:>16.2f}")


def _fancy_lookup_report(report) -> None:
    ui.details(
        f"Indexing {report.index_time:.2f}s ({report.index_note}) · model warm-up {report.warmup_time:.2f}s · "
        "neither is part of the lookup times"
    )
    for q in report.questions:
        title = f"{q.question.id}. [{q.question.kind}] {q.question.question}"
        rows = []
        grep, semantic_ = q.methods
        for rank in range(max(len(grep.found), len(semantic_.found), 1)):
            cells = [str(rank + 1)]
            for method in (grep, semantic_):
                found = method.found[rank] if rank < len(method.found) else None
                cells.append(
                    f"{'✓ ' if found.correct else '  '}{found.name}  {found.path}:{found.start}-{found.end}"
                    if found else ("(nothing found)" if rank == 0 else "")
                )
            rows.append(cells)
        ui.print()
        ui.table(
            ["#", f"grep {', '.join(repr(t) for t in q.question.grep_terms)} → "
                  f"{'hit' if grep.hit else 'miss'} ({grep.seconds * 1000:.2f} ms)",
             f"semantic {q.question.semantic_query!r} → "
             f"{'hit' if semantic_.hit else 'miss'} ({semantic_.seconds * 1000:.2f} ms)"],
            rows, title=title,
        )
        if q.unknown_answers:
            ui.warning(f"no such chunk: {', '.join(q.unknown_answers)}")
    ui.print()
    ui.table(
        ["method", "hits", "avg lookup (ms)"],
        [[r.method, f"{r.hits}/{r.total}", f"{r.avg_ms:.2f}"] for r in report.summary()],
        title="Summary", right=(1, 2),
    )


# ---------------------------------------------------------------- compare


@app.command()
def compare(
    request: str = typer.Argument(..., help="The change to request in both modes."),
    file: str = typer.Option(..., "--file", "-f", help="File inside the workspace to change, e.g. cost_calc.py."),
    test: str = typer.Option(None, "--test", "-t", help="Command that checks the change (run inside each copy)."),
    expect: str = typer.Option(None, "--expect", help="Text the test command must print to pass."),
    workspace: Path = WorkspaceOpt,
    model: str = ModelOpt,
    max_attempts: int = typer.Option(2, "--max-attempts", help="Model calls allowed per edit, including retries."),
) -> None:
    """Request the same change as a whole file and as a diff, then compare the results."""
    ws = _open_workspace(workspace)
    if not model:
        model = typer.prompt("OpenRouter model ID")
    out_root = STATE_DIR / "compare"
    typer.echo(f"Model: {model} | file: {file} | copies in {out_root}/whole and {out_root}/diff")
    typer.echo(f"Test: {test or 'none'}{f'  (expect {expect!r})' if expect else ''}\n")

    guard = BudgetGuard()  # no limit: it only fills the usage ledger
    rows = run_comparison(
        ws, model, request, file, out_root, test, expect, max_attempts, chat_fn=guard.wrap(chat)
    )

    header = (
        f"{'mode':<6} {'edit':<8} {'applied with':<14} {'test':<8} {'calls':>5} "
        f"{'out tokens':>10} {'reasoning':>11} {'time':>7} {'cost':>10}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in rows:
        u = row.proposal.usage
        how = row.edit_detail.removeprefix("applied with ") if row.edit == "applied" else "-"
        typer.echo(
            f"{row.mode:<6} {row.edit:<8} {how:<14} {row.test.status:<8} {u.calls:>5} {_show(u.output_tokens):>10} "
            f"{_show(u.reasoning_tokens):>11} {u.elapsed:>6.1f}s {_show(u.cost, '${:.5f}'):>10}"
        )
    typer.echo()
    for row in rows:
        if row.edit == "FAILED":
            typer.secho(f"{row.mode}: edit failed - {row.edit_detail}", fg=typer.colors.RED)
        if row.test.status not in ("PASS", "not run"):
            typer.secho(f"{row.mode}: test {row.test.status} - {row.test.detail}", fg=typer.colors.YELLOW)


# ---------------------------------------------------------------- budget


def _format_total(total: Total) -> str:
    text = f"{money(total.cost)} ({total.calls} call{'s' if total.calls != 1 else ''})"
    if total.estimated:
        text += f", of which {money(total.estimated)} estimated"
    if total.unknown:
        text += f", {total.unknown} with unknown cost"
    return text


def _print_spending() -> bool:
    ledger = Ledger()
    try:
        report = ledger.report()
    except LedgerError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        return False
    typer.echo(f"Today:       {_format_total(report.today)}")
    typer.echo(f"Last 7 days: {_format_total(report.week)}")
    typer.echo("Per model (all time):")
    width = max((len(m) for m in report.per_model), default=0)
    for model, total in report.per_model.items():
        typer.echo(f"  {model:<{width}}  {_format_total(total)}")
    if not report.per_model:
        typer.echo("  no model calls recorded yet")
    typer.echo()
    return True


@app.command("budget")
def budget_cmd() -> None:
    """Show what model calls cost: today, the last 7 days and per model (from ~/.patchwork/usage.json)."""
    if not _print_spending():
        raise typer.Exit(1)


# ---------------------------------------------------------------- compare-models


@app.command("compare-models")
def compare_models(
    models: tuple[str, str] = typer.Option(..., "--models", help="The two OpenRouter model IDs to compare."),
    revision: str = typer.Option(..., "--revision", help="Git revision both models start from."),
    request_file: Path = typer.Option(..., "--request-file", help="Text file with the request."),
    acceptance: Path = typer.Option(..., "--acceptance", help="Folder with tests the models never see."),
    workspace: Path = WorkspaceOpt,
    max_calls: int = typer.Option(12, "--max-calls", min=1, help="Model calls allowed per model."),
    test_timeout: float = typer.Option(60, "--test-timeout", min=1, help="Seconds a sandboxed test run may take."),
    budget: float = BudgetOpt,
) -> None:
    """Give two models the same request on clean copies of a revision, then test both results."""
    ws = _open_workspace(workspace)
    # Everything that can be wrong is checked before any paid model call.
    try:
        request = request_file.read_text(encoding="utf-8").strip()
        if not request:
            raise SetupError(f"{request_file} is empty")
        check_acceptance(acceptance, ws.root)
        resolve_tree(ws.root, revision)
        sandbox.ensure_image()
    except (OSError, UnicodeDecodeError, SetupError, SandboxError) as exc:
        typer.secho(f"Can't start: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)
    chosen: list[str] = []
    for model in models:
        model = _choose_model(model)
        while model in chosen:
            typer.secho(f"{model} is already in the comparison.", fg=typer.colors.RED)
            model = _choose_model(None)
        chosen.append(model)

    out_root = STATE_DIR / "model-runs"
    typer.echo(
        f"Revision: {revision} | max calls: {max_calls} | test timeout: {test_timeout:g}s | edits: automatic | "
        f"budget: {_budget_text(budget)}{'' if budget is None else ' for both models together'}"
    )
    guard = BudgetGuard(budget)
    started = False
    printers: list[EventPrinter] = []

    def print_budget() -> None:
        if status := guard.status():
            if ui.fancy:
                ui.details(f"💰 {status.removeprefix('budget: ')}", "bold yellow" if guard.share > 0.8 else "")
            else:
                typer.echo(status)
        _print_budget_warnings(guard)

    def make_printer() -> EventPrinter:
        printers.append(EventPrinter(test_timeout))
        return printers[-1]

    def stop_spinners() -> None:
        for printer in printers:
            printer.close()

    def on_start(model: str, folder: Path) -> None:
        nonlocal started
        stop_spinners()
        if started:  # the previous model has just finished
            print_budget()
        started = True
        if ui.fancy:
            ui.rule(f"{model}  →  {folder}")
        else:
            typer.secho(f"\n=== {model} -> {folder}", bold=True)

    try:
        sha, runs = run_models(
            ws.root, revision, request, chosen, acceptance, out_root, sandbox.run_tests, max_calls, test_timeout,
            chat_fn=chat, on_start=on_start, make_event_handler=make_printer,
            budget=guard,
        )
    except SetupError as exc:
        typer.secho(f"Can't start: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        stop_spinners()
        log.warning("Model comparison interrupted by the user")
        typer.secho(f"\nInterrupted. Versions made so far stay in {out_root}.{_budget_suffix(guard)}", fg=typer.colors.YELLOW)
        raise typer.Exit(1)

    finally:
        stop_spinners()
    print_budget()
    if ui.fancy:
        ui.print()
        ui.comparison(list(COLUMNS), [row_cells(r) for r in runs], "Model comparison")
    else:
        typer.echo(f"\n{format_table(runs)}")
    for run in runs:
        for reason in run.reasons:
            typer.secho(f"{run.model}: {_shorten(reason, 300)}", fg=typer.colors.YELLOW)
    results = out_root / RESULTS_FILE
    out_root.mkdir(parents=True, exist_ok=True)
    results.write_text(results_markdown(runs, revision, sha, request, max_calls), encoding="utf-8")
    typer.echo(f"\nSaved to {results}")


# ---------------------------------------------------------------- helpers


def print_diff(diff: str) -> None:
    if ui.fancy:
        ui.diff_panel(diff, _describe_args("apply_diff", {"diff": diff}))
        return
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            typer.secho(line, bold=True)
        elif line.startswith("+"):
            typer.secho(line, fg=typer.colors.GREEN)
        elif line.startswith("-"):
            typer.secho(line, fg=typer.colors.RED)
        elif line.startswith("@@"):
            typer.secho(line, fg=typer.colors.CYAN)
        else:
            typer.echo(line)
    typer.echo()


def _show(value, fmt="{}"):
    return fmt.format(value) if value is not None else "unavailable"


def _format_usage(usage) -> str:
    return (
        f"  model calls: {usage.calls} | input tokens: {_show(usage.input_tokens)} | output tokens: "
        f"{_show(usage.output_tokens)} (reasoning: {_show(usage.reasoning_tokens)}) | time: {usage.elapsed:.1f}s | cost: {_show(usage.cost, '${:.5f}')}"
    )


if __name__ == "__main__":
    app()
