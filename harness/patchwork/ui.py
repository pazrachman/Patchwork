"""Polished terminal output with rich. Only the look: the CLI decides what is shown.

Fancy output is used only on a real terminal without --plain. Pipes, files, dumb terminals and the
tests get the plain text output that cli.py writes with typer. Text from models, files and tools is
always passed as rich Text, never as markup, so brackets in it can't restyle the output.
"""

from __future__ import annotations

from contextlib import contextmanager

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console(highlight=False)  # writes to whatever sys.stdout is at the time
fancy = False

QUILT_COLORS = ("#e4572e", "#f3a712", "#a8c686", "#669bbc", "#7b6d8d", "#29335c")
QUILT = ((0, 1, 2, 3), (4, 5, 0, 1), (2, 3, 4, 5))  # each square a different color from its neighbours

ICONS = {
    "list_files": "📂", "search": "🔍", "semantic_search": "🧭", "read_file": "📖", "read_lines": "📑",
    "apply_diff": "🩹", "run_tests": "🧪",
}
NAME_WIDTH = 16
ARGS_WIDTH = 44
VERIFICATION_STYLES = {"verified": "bold green", "tests failing": "bold red", "failed": "bold red", "unverified": "bold yellow"}


def setup(plain: bool) -> None:
    """Choose the output style once per command."""
    global console, fancy
    console = Console(highlight=False)
    fancy = not plain and console.is_terminal and not console.is_dumb_terminal


def text(value: str, style: str = "") -> Text:
    return Text(value, style=style)


def print(*renderables, **kwargs) -> None:  # noqa: A001 - mirrors console.print
    console.print(*renderables, **kwargs)


# ---------------------------------------------------------------- banner


def _quilt() -> Text:
    quilt = Text()
    for n, row in enumerate(QUILT):
        if n:
            quilt.append("\n")
        for color in row:
            quilt.append("██", style=QUILT_COLORS[color])
            quilt.append(" ")
    return quilt


def banner(version: str, details: list[tuple[str, str]], hint: str) -> None:
    """The quilt, the name, then the session's settings as aligned key/value pairs."""
    title = Text.assemble(("PATCHWORK", "bold"), f"  v{version}\n", ("your terminal coding agent", "dim italic"))
    head = Table.grid(padding=(0, 2))
    head.add_row(_quilt(), title)
    settings = Table.grid(padding=(0, 2))
    settings.add_column(style="dim", justify="right")
    settings.add_column()
    for key, value in details:
        settings.add_row(key, Text(value))
    console.print(Panel(Group(head, Text(), settings), border_style="#669bbc", expand=False, padding=(1, 2)))
    console.print(Text(hint, style="dim"))
    console.print()


# ---------------------------------------------------------------- live steps


class Spinner:
    """A spinner that can be started and stopped from event callbacks. Stopping twice is fine."""

    def __init__(self):
        self._status: Status | None = None

    def start(self, message: str) -> None:
        if not fancy:
            return
        self.stop()
        self._status = console.status(Text(message, style="dim"), spinner="dots")
        self._status.start()

    def stop(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None


@contextmanager
def spinner(message: str):
    s = Spinner()
    s.start(message)
    try:
        yield
    finally:
        s.stop()


def tool_line(ok: bool, name: str, args: str, result: str) -> None:
    """'✓ 📖 read_file        calc.py                     5 lines', one line, aligned."""
    line = Text.assemble(
        ("✓ " if ok else "✗ ", "bold green" if ok else "bold red"),
        f"{ICONS.get(name, '🔧')} ",
        (name.ljust(NAME_WIDTH), "bold cyan"),
    )
    shown = Text(args)
    shown.truncate(ARGS_WIDTH, overflow="ellipsis", pad=True)
    line.append_text(shown)
    line.append(" ")
    line.append(" ".join(result.split()), style="green" if ok else "red")
    console.print(line, no_wrap=True, overflow="ellipsis")


def test_run(
    summary: str, status: str, detail: str, elapsed: float, failures: list[tuple[str, str]], command: str,
    show_summary: bool = True,
) -> None:
    """A test run under its tool line. show_summary=False when the tool line already says it."""
    style = {"passed": "green", "failed": "red"}.get(status, "yellow")
    if show_summary or detail:
        line = Text.assemble("    🧪 ", (summary, f"bold {style}"))
        if detail:
            line.append(f" ({detail})", style=style)
        line.append(f"  {elapsed:.1f}s", style="dim")
        console.print(line)
    for name, message in failures:
        console.print(Text.assemble("       ✗ ", (name, "red"), (f": {message}" if message else "", "dim")))
    if command and status not in ("passed", "failed"):
        console.print(Text(f"       $ {command}", style="dim"), overflow="fold")


# ---------------------------------------------------------------- diffs, results, status


def diff_panel(diff: str, title: str) -> None:
    body = Syntax(diff.rstrip("\n"), "diff", theme="ansi_dark", background_color="default", word_wrap=True)
    console.print(Panel(body, title=Text(f"🩹 {title}"), title_align="left", border_style="cyan"))


def result_panel(markdown: str) -> None:
    console.print(Panel(Markdown(markdown.strip()), title="Result", title_align="left", border_style="green"))


def status_line(model: str, calls: str, tests: str, tests_status: str, budget: str, budget_warn: bool) -> None:
    """model │ calls │ tests │ 💰 budget"""
    sep = (" │ ", "dim")
    console.print(Text.assemble(
        (model, "bold cyan"), sep, ("calls ", "dim"), calls, sep,
        (tests, VERIFICATION_STYLES.get(tests_status, "")), sep,
        ("💰 " + budget, "bold yellow" if budget_warn else ""),
    ))


def details(value: str, style: str = "dim") -> None:
    console.print(Text(value, style=style))


def rule(title: str) -> None:
    console.print()
    console.rule(Text(title, style="bold"), align="left", style="#669bbc")


def warning(value: str) -> None:
    console.print(Text(f"⚠ {value}", style="bold yellow"))


# ---------------------------------------------------------------- tables

CELL_STYLES = {
    "PASS": "bold green", "FAIL": "bold red", "ERROR": "bold red", "hit": "green", "miss": "red", "done": "green",
}


def _cell(value: str) -> Text:
    style = CELL_STYLES.get(value, "")
    if value.startswith("FAILED"):
        style = "bold red"
    elif value.count("/") == 1 and value.replace("/", "").isdigit():
        a, b = value.split("/")
        style = "green" if a == b else "yellow"
    elif value == "unavailable":
        style = "dim"
    return Text(value, style=style)


def table(columns: list[str], rows: list[list[str]], title: str | None = None, right: tuple[int, ...] = ()) -> None:
    if title:  # a Table title wraps to the table's width; a line of its own does not
        console.print(Text(title, style="bold"))
    grid = Table(header_style="bold", border_style="dim")
    for n, name in enumerate(columns):
        grid.add_column(Text(name), justify="right" if n in right else "left", overflow="fold")
    for row in rows:
        grid.add_row(*(_cell(c) for c in row))
    console.print(grid)


def comparison(columns: list[str], rows: list[list[str]], title: str) -> None:
    """One column per model and one row per measure: nine measures side by side don't fit a terminal."""
    console.print(Text(title, style="bold"))
    grid = Table(header_style="bold", border_style="dim")
    grid.add_column("", style="dim", no_wrap=True)
    for row in rows:
        grid.add_column(Text(row[0]), overflow="fold")
    for n, measure in enumerate(columns[1:], start=1):
        grid.add_row(measure, *(_cell(row[n]) for row in rows))
    console.print(grid)
