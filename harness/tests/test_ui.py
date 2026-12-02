"""Rich output: used only on a terminal without --plain; plain text everywhere else."""

import io
import json

import pytest
from rich.console import Console
from typer.testing import CliRunner

from patchwork import cli, models, sandbox, tools, ui
from patchwork.sandbox import TestFailure, TestRun
from test_milestone3 import FakeChat, GOOD_DIFF, ORIGINAL, reply, tool_call, ws  # noqa: F401
from test_milestone7b import Runner, TwoModels, repo  # noqa: F401


@pytest.fixture
def terminal(monkeypatch):
    """Make ui.setup see a real color terminal, and keep what it prints."""
    out = io.StringIO()

    def fake_console(**kwargs):
        return Console(file=out, force_terminal=True, color_system="truecolor", width=110, **kwargs)

    monkeypatch.setattr(ui, "Console", fake_console)
    return out


def invoke(*args, stdin=""):
    return CliRunner().invoke(cli.app, list(args), input=stdin)


def plain_text(out: io.StringIO) -> str:
    """The terminal output without color codes."""
    import re

    return re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out.getvalue())


# ---------------------------------------------------------------- choosing the style


def test_plain_when_not_a_terminal():
    ui.setup(plain=False)  # pytest captures stdout: not a terminal
    assert ui.fancy is False


def test_fancy_on_a_terminal_unless_plain(terminal):
    ui.setup(plain=False)
    assert ui.fancy is True
    ui.setup(plain=True)
    assert ui.fancy is False


def test_dumb_terminal_is_plain(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(ui, "Console", lambda **kw: Console(file=io.StringIO(), force_terminal=True, **kw))
    ui.setup(plain=False)
    assert ui.fancy is False


def test_plain_option_is_accepted(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = invoke("--plain", "budget")
    assert result.exit_code == 0 and "Today:" in result.output


# ---------------------------------------------------------------- a whole fancy session


@pytest.fixture
def session_out(ws, tmp_path, monkeypatch, terminal):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    runs = iter([
        TestRun("docker run", 60, "failed", passed=1, failed=1, failures=[TestFailure("t::a", "assert 1 == 2")]),
        TestRun("docker run", 60, "passed", passed=2),
    ])
    monkeypatch.setattr(tools, "default_test_runner", lambda w, t: next(runs))
    fake = FakeChat(
        reply(tool_calls=[tool_call("1", "list_files"), tool_call("2", "search", pattern="[red]total")]),
        reply(tool_calls=[tool_call("3", "read_file", path="calc.py"), tool_call("4", "run_tests")]),
        reply(tool_calls=[tool_call("5", "apply_diff", diff=GOOD_DIFF), tool_call("6", "read_file", path="nope.py")]),
        reply("Done: **doubled** the total.\n\n- one\n- two"),
    )
    monkeypatch.setattr(cli, "chat", fake)
    priced = [{"id": "fake/model", "supported_parameters": ["tools"], "pricing": {"prompt": "0", "completion": "0.0000001"}}]
    monkeypatch.setattr(models, "fetch_models", lambda: priced)
    result = invoke("run", "-w", str(ws.root), "-m", "fake/model", "--budget", "0.0005", stdin="double\ny\nexit\n")
    assert result.exit_code == 0, result.output
    return result.output, plain_text(terminal)


def test_banner_has_the_quilt_and_settings(session_out):
    typer_out, out = session_out
    assert "██" in out and "PATCHWORK" in out and "your terminal coding agent" in out
    assert "edit mode" in out and "budget" in out and "$0.0005" in out
    assert "+------" not in out and "+------" not in typer_out  # not the plain banner


def test_one_aligned_line_per_tool_call(session_out):
    _, out = session_out
    lines = {
        name: next(l for l in out.splitlines() if f" {name} " in l and l.lstrip()[:1] in "✓✗")
        for name in ("list_files", "search", "run_tests", "apply_diff")
    }
    assert lines["list_files"].startswith("✓ 📂 list_files") and "1 file" in lines["list_files"]
    assert "'[red]total'" in lines["search"]  # brackets from the model are shown, not used as markup
    assert lines["run_tests"].startswith("✓ 🧪 run_tests") and "1 passed, 1 failed" in lines["run_tests"]
    assert "✗ t::a: assert 1 == 2" in out
    failed_read = [l for l in out.splitlines() if l.startswith("✗ 📖 read_file")]
    assert len(failed_read) == 1 and "nope.py" in failed_read[0]
    starts = {l.index(n) for n, l in lines.items()}
    assert len(starts) == 1  # every tool name starts in the same column
    columns = {l.index("calc.py") for l in out.splitlines() if l[:1] in "✓✗" and "calc.py" in l}
    assert len(columns) == 1  # and so do the arguments


def test_diff_panel_result_panel_and_status_line(session_out):
    typer_out, out = session_out
    assert "╭─ 🩹 calc.py (+1 -1)" in out and "+    return (a + b) * 2" in out
    assert "Apply this change?" in typer_out
    assert "╭─ Result" in out and "Done: doubled the total." in out and "**" not in out  # rendered markdown
    assert "• one" in out
    status = next(l for l in out.splitlines() if l.startswith("fake/model │"))
    assert status.split(" │ ") == ["fake/model", "calls 4/8", "Verified: 2 passed", "💰 $0.0004 / $0.0005 (80%)"]
    assert "stopped: done · tokens in 200 / out 40" in out


def test_status_line_turns_yellow_past_80_percent(terminal):
    ui.setup(plain=False)
    ui.status_line("m", "1/8", "No edits", "no edits", "$0.9 / $1 (90%)", True)
    ui.status_line("m", "1/8", "No edits", "no edits", "$0.1 / $1 (10%)", False)
    warn, calm = terminal.getvalue().splitlines()
    assert "\x1b[1;33m💰 $0.9" in warn and "\x1b[1;33m" not in calm


def test_spinner_runs_only_while_waiting(terminal, monkeypatch):
    ui.setup(plain=False)
    started = []

    class FakeStatus:
        def __init__(self, message, spinner):
            self.message = str(message)

        def start(self):
            started.append(("start", self.message))

        def stop(self):
            started.append(("stop", self.message))

    monkeypatch.setattr(ui.console, "status", FakeStatus)
    printer = cli.EventPrinter()
    printer(cli.AgentEvent("model_call", 1))
    printer(cli.AgentEvent("tool_call", 1, "read_file", {"path": "a.py"}))
    printer(cli.AgentEvent("tool_result", 1, "read_file", {"path": "a.py"}, "x\n", True))
    printer(cli.AgentEvent("model_call", 2))
    printer.close()
    printer.close()
    assert started == [
        ("start", "Thinking… (model call 1)"), ("stop", "Thinking… (model call 1)"),
        ("start", "Thinking… (model call 2)"), ("stop", "Thinking… (model call 2)"),
    ]


def test_no_spinner_in_plain_mode(monkeypatch):
    ui.setup(plain=True)
    monkeypatch.setattr(ui.console, "status", lambda *a, **k: pytest.fail("spinner in plain mode"))
    with ui.spinner("x"):
        pass


# ---------------------------------------------------------------- tables


def test_compare_models_table(repo, monkeypatch, terminal):  # noqa: F811
    monkeypatch.setattr(sandbox, "ensure_image", lambda: None)
    monkeypatch.setattr(sandbox, "run_tests", Runner())
    monkeypatch.setattr(cli, "chat", TwoModels([]))
    result = invoke(
        "compare-models", "--revision", "before", "--request-file", "request.txt", "--acceptance", "acceptance",
        "--models", "fake/model", "fake/other",
    )
    assert result.exit_code == 0, result.output
    out = plain_text(terminal)
    assert "Model comparison" in out
    header = next(l for l in out.splitlines() if l.startswith("┃"))
    assert "┃ fake/model" in header and "┃ fake/other" in header  # one column per model
    rows = {l.split("│")[1].strip(): [c.strip() for c in l.split("│")[2:4]] for l in out.splitlines() if l.startswith("│ ")}
    assert rows["visible tests"] == ["7/7", "7/7"] and rows["acceptance"] == ["PASS", "PASS"]
    assert rows["stop reason"] == ["done", "done"] and rows["cost"] == ["$0.00030", "$0.00010"]
    assert "fake/model  →" in out and "=== fake/model" not in out
    assert "Saved to" in result.output


def test_lookup_eval_tables(ws, tmp_path, monkeypatch, terminal):  # noqa: F811
    from patchwork.semantic import SemanticIndex
    from test_milestone6b import FakeEmbedder, question

    monkeypatch.chdir(tmp_path)
    ws.write("shop.py", "def price():\n    return 1\n")
    path = tmp_path / "q.json"
    path.write_text(json.dumps([vars(question())]))
    monkeypatch.setattr(cli, "get_index", lambda w: SemanticIndex(w, FakeEmbedder({"shop.price": [1, 0]})))
    result = invoke("lookup-eval", str(path), "-w", str(ws.root))
    assert result.exit_code == 0, result.output
    out = plain_text(terminal)
    assert "1. [plain English] where?" in out and "→ miss" in out and "→ hit" in out
    assert "✓ shop.price  shop.py:1-2" in out
    assert "Summary" in out and "┃ method" in out
    assert next(l for l in out.splitlines() if "semantic" in l and "1/1" in l)
