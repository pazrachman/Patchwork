"""Milestone 5a tests: list_files, read_lines and search, the shared exclusions, and a first
message that holds only the request. No network, no Docker."""

import json
import shutil
import stat

import pytest

from patchwork import tools
from patchwork.agent import SYSTEM_PROMPT, run_agent
from patchwork.tools import TOOL_SCHEMAS, execute_tool
from patchwork.workspace import Workspace
from test_milestone3 import FakeChat, cli_env, reply, run_cli, tool_call  # noqa: F401 (fixture)

ENGINE = "".join(f"def step_{n}():\n    return {n}  # total\n\n" for n in range(1, 11))  # 30 lines
UTILS = "TOTAL = 0\n\n\ndef add_total(x):\n    return TOTAL + x\n"

SECRET = "total_secret_value"  # appears only in files that must stay hidden

HIDDEN = {
    ".env": f"API_KEY={SECRET}\n",
    ".env.local": f"API_KEY={SECRET}\n",
    ".git/config": f"[core] {SECRET}\n",
    ".git/HEAD": "ref: refs/heads/main total\n",
    ".venv/lib/site.py": f"{SECRET} = 1\n",
    "venv/lib/site.py": f"{SECRET} = 1\n",
    "node_modules/pkg/index.js": f"var {SECRET} = 1;\n",
    "__pycache__/engine.cpython-312.pyc": f"{SECRET}\n",
    ".pytest_cache/v/cache/lastfailed": f"{SECRET}\n",
    ".patchwork/patchwork.log": f"{SECRET}\n",
    "pkg/old.pyc": f"{SECRET}\n",
    "pkg/pkg.egg-info/PKG-INFO": f"{SECRET}\n",
}


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = Workspace(root)
    workspace.write("billing_engine.py", ENGINE)
    workspace.write("helpers/money_utils.py", UTILS)
    workspace.write("README.md", "Billing project.\nThe total is computed in the engine.\n")
    for rel, text in HIDDEN.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\0\0total" + SECRET.encode())
    return workspace


def call(ws, name, read_hashes=None, **args):
    return execute_tool(ws, name, json.dumps(args), lambda d: True, read_hashes)


def assert_nothing_hidden(output):
    assert SECRET not in output
    for rel in list(HIDDEN) + ["logo.png"]:
        assert rel not in output, rel
    for name in (".env", ".git", ".venv", "venv/", "node_modules", "__pycache__", ".pytest_cache", ".patchwork", ".pyc"):
        assert name not in output, name


# ---------------------------------------------------------------- schemas


def test_new_tools_have_schemas():
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    assert {"list_files", "read_lines", "search"} <= set(names)
    by_name = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}
    assert by_name["read_lines"]["required"] == ["path", "start", "end"]
    assert by_name["search"]["required"] == ["pattern"]
    assert "required" not in by_name["list_files"]


# ---------------------------------------------------------------- list_files


def test_list_files_recursive_with_line_counts(ws):
    out = call(ws, "list_files")
    assert out.splitlines() == [
        "README.md (2 lines)",
        "billing_engine.py (30 lines)",
        "helpers/money_utils.py (5 lines)",
    ]
    assert call(ws, "list_files", path=".") == out
    assert call(ws, "list_files", path="") == out  # empty means the whole workspace


def test_list_files_subfolder_and_errors(ws):
    assert call(ws, "list_files", path="helpers") == "helpers/money_utils.py (5 lines)"
    assert call(ws, "list_files", path="nope").startswith("Error: folder not found")
    assert "outside the workspace" in call(ws, "list_files", path="..")
    assert "not allowed" in call(ws, "list_files", path=".git")
    (ws.root / "empty").mkdir()
    assert call(ws, "list_files", path="empty") == "No files found under empty."


def test_list_files_skips_symlink_outside_workspace(ws, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text(f"{SECRET}\n")
    (ws.root / "link.py").symlink_to(outside)
    out = call(ws, "list_files")
    assert "link.py" not in out
    assert call(ws, "search", pattern=SECRET).startswith("No matches")


# ---------------------------------------------------------------- exclusions


def test_hidden_files_never_listed_or_searched(ws):
    assert_nothing_hidden(call(ws, "list_files"))
    assert call(ws, "search", pattern=SECRET).startswith("No matches")
    assert_nothing_hidden(call(ws, "search", pattern="total"))
    assert_nothing_hidden(call(ws, "search", pattern="API_KEY|core|ref", regex=True))


@pytest.mark.parametrize("rel", [".env", ".env.local", ".git/config", "node_modules/pkg/index.js", "pkg/old.pyc"])
def test_hidden_files_cannot_be_read_or_searched_directly(ws, rel):
    for out in (
        call(ws, "read_file", path=rel),
        call(ws, "read_lines", path=rel, start=1, end=5),
        call(ws, "search", pattern="API", path=rel),
        call(ws, "list_files", path=rel),
    ):
        assert out.startswith("Error:") and "not allowed" in out
        assert SECRET not in out


def test_binary_file_is_refused_by_read_lines(ws):
    assert call(ws, "read_lines", path="logo.png", start=1, end=2) == "Error: logo.png is a binary file"


def test_sandbox_copy_uses_the_same_exclusions(ws, tmp_path):
    from patchwork import sandbox

    dest = tmp_path / "copy"
    sandbox.copy_workspace(ws, dest)
    copied = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert not any(rel in copied for rel in HIDDEN)


# ---------------------------------------------------------------- read_lines


def test_read_lines_prefixes_line_numbers(ws):
    out = call(ws, "read_lines", path="billing_engine.py", start=4, end=6)
    assert out.splitlines() == [
        "4: def step_2():",
        "5:     return 2  # total",
        "6: ",
        "(lines 4-6 of 30 in billing_engine.py)",
    ]


def test_read_lines_clamps_to_file_length(ws):
    out = call(ws, "read_lines", path="helpers/money_utils.py", start=0, end=999)
    assert out.splitlines() == [
        "1: TOTAL = 0",
        "2: ",
        "3: ",
        "4: def add_total(x):",
        "5:     return TOTAL + x",
        "(lines 1-5 of 5 in helpers/money_utils.py)",
    ]


def test_read_lines_errors_and_string_numbers(ws):
    assert call(ws, "read_lines", path="README.md", start=5, end=9) == (
        "Error: start line 5 is past the end of README.md (2 lines)"
    )
    assert call(ws, "read_lines", path="README.md", start=2, end=1) == "Error: end (1) is before start (2)"
    assert "must be an integer" in call(ws, "read_lines", path="README.md", start="one", end=2)
    assert "missing required argument 'end'" in call(ws, "read_lines", path="README.md", start=1)
    assert call(ws, "read_lines", path="README.md", start="2", end="2").startswith("2: The total")
    assert call(ws, "read_lines", path="missing.py", start=1, end=2) == "Error: file not found: missing.py"


def test_read_lines_caps_lines_per_call(ws, monkeypatch):
    monkeypatch.setattr(tools, "MAX_READ_LINES", 3)
    out = call(ws, "read_lines", path="billing_engine.py", start=1, end=30)
    assert out.splitlines()[-1] == "(lines 1-3 of 30 in billing_engine.py; at most 3 lines per call)"


# ---------------------------------------------------------------- read_lines counts as a read

PATCH = """--- a/billing_engine.py
+++ b/billing_engine.py
@@ -28,3 +28,3 @@
 def step_10():
-    return 10  # total
+    return 100  # total

"""


def test_read_lines_counts_as_read_for_apply_diff(ws):
    hashes = {}
    refused = call(ws, "apply_diff", hashes, diff=PATCH)
    assert "has not been read" in refused and "read_lines" in refused

    call(ws, "read_lines", hashes, path="billing_engine.py", start=1, end=2)  # any range will do
    assert hashes["billing_engine.py"] == tools.file_hash(ws.read("billing_engine.py"))  # whole file
    out = call(ws, "apply_diff", hashes, diff=PATCH)
    assert out.startswith("Patch applied to billing_engine.py")
    assert "return 100" in ws.read("billing_engine.py")


def test_read_lines_then_outside_change_is_stale(ws):
    hashes = {}
    call(ws, "read_lines", hashes, path="billing_engine.py", start=28, end=30)
    ws.write("billing_engine.py", ENGINE + "# changed\n")
    assert "changed since you last read it" in call(ws, "apply_diff", hashes, diff=PATCH)


# ---------------------------------------------------------------- search


def test_search_format_and_literal_by_default(ws):
    out = call(ws, "search", pattern="TOTAL +")
    assert out == "helpers/money_utils.py:5:     return TOTAL + x"
    assert call(ws, "search", pattern="step_.0", regex=False).startswith("No matches")
    assert call(ws, "search", pattern="step_.0", regex=True) == "billing_engine.py:28: def step_10():"


def test_search_in_folder_and_file(ws):
    assert call(ws, "search", pattern="TOTAL", path="helpers").splitlines() == [
        "helpers/money_utils.py:1: TOTAL = 0",
        "helpers/money_utils.py:5:     return TOTAL + x",
    ]
    assert call(ws, "search", pattern="total", path="README.md") == "README.md:2: The total is computed in the engine."


def test_search_cuts_at_50_hits_with_note(ws):
    ws.write("many.txt", "".join(f"hit {n}\n" for n in range(1, 81)))
    lines = call(ws, "search", pattern="hit", path="many.txt").splitlines()
    assert len(lines) == 51
    assert lines[0] == "many.txt:1: hit 1" and lines[49] == "many.txt:50: hit 50"
    assert lines[50] == "(results cut: showing the first 50 of 80 matches; narrow the pattern or the path)"
    assert tools.search_hit_count("\n".join(lines)) == 80


def test_search_errors(ws):
    assert call(ws, "search", pattern="(", regex=True).startswith("Error: invalid regular expression")
    assert call(ws, "search", pattern="x", path="nope") == "Error: path not found: nope"
    assert "must be a non-empty string" in call(ws, "search", pattern="")
    assert "must be true or false" in call(ws, "search", pattern="x", regex="maybe")


# ---------------------------------------------------------------- ripgrep and fallback

SEARCH_CASES = [
    {"pattern": "total"},
    {"pattern": "TOTAL", "path": "helpers"},
    {"pattern": r"step_\d+\(\)", "regex": True},
    {"pattern": "return 1"},
    {"pattern": "def ", "path": "billing_engine.py"},
    {"pattern": "hit"},
    {"pattern": "nothing matches this"},
    {"pattern": "-v"},  # looks like a flag
]


def _extra_files(ws):
    ws.write("many.txt", "".join(f"hit {n}\n" for n in range(1, 81)))
    ws.write("crlf.txt", "first total\r\nsecond\r\n")
    ws.write("flags.txt", "use -v for verbose\n")
    ws.write("long.txt", "total " + "x" * 500 + "\n")
    ws.write("no_newline.txt", "last line total")


def _python_only(ws, monkeypatch, case):
    monkeypatch.setattr(tools, "RG_COMMAND", "definitely-not-a-real-rg-binary")
    return call(ws, "search", **case)


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep (rg) is not installed")
@pytest.mark.parametrize("case", SEARCH_CASES)
def test_ripgrep_and_fallback_give_same_output(ws, monkeypatch, case):
    _extra_files(ws)
    with_rg = call(ws, "search", **case)
    assert_nothing_hidden(with_rg)
    assert with_rg == _python_only(ws, monkeypatch, case)


def test_ripgrep_path_is_used_when_installed(ws, monkeypatch):
    seen = []
    monkeypatch.setattr(tools, "_find_rg", lambda: "/fake/rg")
    monkeypatch.setattr(tools, "_search_rg", lambda *a: seen.append(a) or [("README.md", 2, "The total")])
    assert call(ws, "search", pattern="total") == "README.md:2: The total"
    rg, _, files, pattern, regex = seen[0]
    assert rg == "/fake/rg" and pattern == "total" and regex is False
    assert files == ["README.md", "billing_engine.py", "helpers/money_utils.py"]  # exclusions applied first


@pytest.mark.parametrize("script", ["exit 2", "echo garbage-without-separators; exit 0"])
def test_broken_ripgrep_falls_back_to_python(ws, monkeypatch, tmp_path, script):
    fake_rg = tmp_path / "rg"
    fake_rg.write_text(f"#!/bin/sh\n{script}\n")
    fake_rg.chmod(fake_rg.stat().st_mode | stat.S_IEXEC)
    _extra_files(ws)
    expected = {json.dumps(c): _python_only(ws, monkeypatch, c) for c in SEARCH_CASES}
    monkeypatch.setattr(tools, "RG_COMMAND", str(fake_rg))
    for case in SEARCH_CASES:
        assert call(ws, "search", **case) == expected[json.dumps(case)]


def test_fake_ripgrep_output_is_parsed(ws, monkeypatch, tmp_path):
    """Output in ripgrep's --null format becomes the same lines the fallback prints."""
    fake_rg = tmp_path / "rg"
    fake_rg.write_text(
        "#!/bin/sh\n"
        "printf 'helpers/money_utils.py\\0005:    return TOTAL + x\\n'\n"
        "printf 'helpers/money_utils.py\\0001:TOTAL = 0\\r\\n'\n"
    )
    fake_rg.chmod(fake_rg.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(tools, "RG_COMMAND", str(fake_rg))
    assert call(ws, "search", pattern="TOTAL", path="helpers") == _python_only(
        ws, monkeypatch, {"pattern": "TOTAL", "path": "helpers"}
    )


# ---------------------------------------------------------------- first message


def test_first_message_has_no_filenames_or_contents(ws):
    fake = FakeChat(reply("done"))
    run_agent(ws, "fake/model", "make the total double", 2, lambda d: True, fake)
    system, user = fake.sent[0]
    assert user == {"role": "user", "content": "make the total double"}
    sent = system["content"] + user["content"]
    for rel in ["billing_engine.py", "money_utils.py", "helpers", "README.md"]:
        assert rel not in sent
    assert "step_1" not in sent and "TOTAL = 0" not in sent
    assert "list_files" in SYSTEM_PROMPT and "search" in SYSTEM_PROMPT


def test_agent_discovers_files_with_tools(ws):
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "list_files")]),
        reply(tool_calls=[tool_call("c2", "search", pattern="step_10")]),
        reply(tool_calls=[tool_call("c3", "read_lines", path="billing_engine.py", start=28, end=30)]),
        reply(tool_calls=[tool_call("c4", "apply_diff", diff=PATCH)]),
        reply("Changed step_10."),
    )
    result = run_agent(ws, "fake/model", "make step 10 return 100", 6, lambda d: True, fake)
    assert result.edits == 1
    results = [m["content"] for m in fake.sent[-1] if m["role"] == "tool"]
    assert "billing_engine.py (30 lines)" in results[0]
    assert results[1] == "billing_engine.py:28: def step_10():"
    assert results[2].startswith("28: def step_10():")
    assert results[3].startswith("Patch applied")


# ---------------------------------------------------------------- CLI


def test_cli_prints_new_tool_calls(cli_env, monkeypatch):
    # cli_env uses this module's ws fixture: README.md, billing_engine.py, helpers/money_utils.py
    cli_env.write("helpers/more.py", "x = 1  # total\ny = 2  # total\n")
    fake = FakeChat(
        reply(tool_calls=[tool_call("c1", "list_files")]),
        reply(tool_calls=[tool_call("c2", "search", pattern="total", path="helpers")]),
        reply(tool_calls=[tool_call("c3", "search", pattern=r"x\s=", regex=True)]),
        reply(tool_calls=[tool_call("c4", "read_lines", path="billing_engine.py", start=1, end=2)]),
        reply("Nothing to change."),
    )
    out = run_cli(monkeypatch, fake, cli_env, "look around\nexit\n")
    assert "→ list_files ." in out
    assert "✓ 4 files" in out
    assert "→ search 'total' in helpers" in out
    assert "✓ 3 hits" in out  # add_total in money_utils.py, two lines in more.py
    assert "→ search 'x\\\\s=' (regex)" in out
    assert "✓ 1 hit" in out
    assert "→ read_lines billing_engine.py:1-2" in out
    assert "✓ lines 1-2 of 30 in billing_engine.py" in out
