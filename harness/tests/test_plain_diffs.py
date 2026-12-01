"""Only plain text edits, creates and deletes: no diff may change a file its ---/+++ headers don't name."""

import json
import os

import pytest

from patchwork import patching
from patchwork.patching import PatchError, apply_patch, check_plain
from patchwork.sandbox import TestRun
from patchwork.tools import execute_tool
from patchwork.workspace import Workspace

EDIT = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"

# Sections that git obeys although they have no ---/+++ headers (or whose headers hide something).
SECTIONS = {
    "rename": "diff --git a/cfg.txt b/pytest.ini\nsimilarity index 100%\nrename from cfg.txt\nrename to pytest.ini\n",
    "bare rename": "diff --git a/cfg.txt b/new.txt\nrename from cfg.txt\nrename to new.txt\n",
    "old rename": "diff --git a/cfg.txt b/new.txt\nrename old cfg.txt\nrename new new.txt\n",
    "copy": "diff --git a/.env b/leak.txt\nsimilarity index 100%\ncopy from .env\ncopy to leak.txt\n",
    "bare copy": "diff --git a/.env b/leak.txt\ncopy from .env\ncopy to leak.txt\n",
    "mode change": "diff --git a/cfg.txt b/cfg.txt\nold mode 100644\nnew mode 100755\n",
    "executable": (
        "diff --git a/run.sh b/run.sh\nnew file mode 100755\n--- /dev/null\n+++ b/run.sh\n@@ -0,0 +1 @@\n+x\n"
    ),
    "symlink": (
        "diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n@@ -0,0 +1 @@\n+.env\n"
        "\\ No newline at end of file\n"
    ),
    "binary": (
        "diff --git a/blob b/blob\nnew file mode 100644\nindex 0000000..1234567\nGIT binary patch\n"
        "literal 1\nIcmZPo\n\nliteral 0\nHcmV?d00001\n\n"
    ),
    "binary differs": "diff --git a/blob b/blob\nBinary files a/blob and b/blob differ\n",
}
KINDS = {
    **dict.fromkeys(("rename", "bare rename", "old rename", "copy", "bare copy"), "rename or copy"),
    **dict.fromkeys(("mode change", "executable", "symlink"), "mode-change"),
    **dict.fromkeys(("binary", "binary differs"), "binary"),
}

# No forbidden line, but git would change a file that no plain header names.
HIDDEN = {
    "empty create": "diff --git a/pytest.ini b/pytest.ini\nnew file mode 100644\nindex 0000000..e69de29\n",
    "empty delete": "diff --git a/tests/__init__.py b/tests/__init__.py\ndeleted file mode 100644\nindex e69de29..0000000\n",
}


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "tests").mkdir(parents=True)
    (root / "calc.py").write_text("a = 1\n")
    (root / "cfg.txt").write_text("[pytest]\n")
    (root / "tests/__init__.py").write_text("")
    (root / ".env").write_text("KEY=dummy\n")
    return Workspace(root)


def snapshot(ws):
    return {
        p.relative_to(ws.root).as_posix(): (p.is_symlink(), p.read_bytes(), p.stat().st_mode)
        for p in ws.root.rglob("*") if p.is_file() or p.is_symlink()
    }


def apply(ws, diff):
    """The tool, with edits approved and no read check, so only the diff rules can refuse."""
    return execute_tool(
        ws, "apply_diff", json.dumps({"diff": diff}), lambda d: True, None,
        test_runner=lambda w, t: TestRun("", t, "passed", passed=1),
    )


def assert_refused(ws, diff, text):
    before = snapshot(ws)
    for wrapped in (diff, f"Here it is:\n```diff\n{diff}```\n"):
        output = apply(ws, wrapped)
        assert output.startswith("Error: patch re") and text in output, output
        assert snapshot(ws) == before
    with pytest.raises(PatchError):  # `patchwork apply` and diff mode use this directly
        apply_patch(ws, diff)
    assert snapshot(ws) == before


@pytest.mark.parametrize("name", SECTIONS)
def test_forbidden_section_after_an_edit_is_refused(ws, name):
    assert_refused(ws, EDIT + SECTIONS[name], f"contains a {KINDS[name]} line")


@pytest.mark.parametrize("name", SECTIONS)
def test_forbidden_section_before_an_edit_is_refused(ws, name):
    assert_refused(ws, SECTIONS[name] + "diff --git a/calc.py b/calc.py\n" + EDIT, f"contains a {KINDS[name]} line")


def test_windows_line_endings_do_not_hide_a_rename(ws):
    assert_refused(ws, (EDIT + SECTIONS["rename"]).replace("\n", "\r\n"), "contains a rename or copy line")


@pytest.mark.parametrize("name", HIDDEN)
def test_files_without_headers_are_refused(ws, name):
    assert_refused(ws, EDIT + HIDDEN[name], "without plain '---' and '+++' headers")


def test_quoted_paths_cannot_hide_a_protected_or_secret_file(ws):
    for quoted in (r'"\160ytest.ini"', r'"\056env2"', r'"\164ests/new.py"'):
        diff = f"--- /dev/null\n+++ {quoted}\n@@ -0,0 +1 @@\n+x\n"
        assert_refused(ws, diff, "without plain '---' and '+++' headers")


def test_plain_edit_create_and_delete_still_work(ws):
    diff = (
        "diff --git a/calc.py b/calc.py\nindex 1111111..2222222 100644\n" + EDIT
        + "diff --git a/new.py b/new.py\nnew file mode 100644\nindex 0000000..3333333\n"
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+b = 1\n"
        "diff --git a/cfg.txt b/cfg.txt\ndeleted file mode 100644\nindex 4444444..0000000\n"
        "--- a/cfg.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-[pytest]\n"
    )
    assert apply(ws, diff).startswith("Patch applied")
    assert ws.read("calc.py") == "a = 2\n" and ws.read("new.py") == "b = 1\n"
    assert not (ws.root / "cfg.txt").exists()


def test_executable_files_can_be_edited_and_keep_their_mode(ws):
    os.chmod(ws.root / "calc.py", 0o755)
    diff = "diff --git a/calc.py b/calc.py\nindex 1111111..2222222 100755\n" + EDIT
    assert apply(ws, diff).startswith("Patch applied")
    assert (ws.root / "calc.py").stat().st_mode & 0o111


def test_file_content_may_contain_the_forbidden_words(ws):
    text = "rename from a\ncopy from b\nold mode 100644\nGIT binary patch\nBinary files a and b differ\n"
    added = "".join(f"+{line}\n" for line in text.splitlines())
    assert apply(ws, f"--- /dev/null\n+++ b/notes.txt\n@@ -0,0 +1,5 @@\n{added}").startswith("Patch applied")
    assert ws.read("notes.txt") == text
    check_plain("".join(f"{c}{line}\n" for c in " +-" for line in text.splitlines()))


def test_words_in_the_reply_around_the_diff_do_not_matter():
    reply = f"copy from the docs: rename to x\nrename from here\n```diff\n{EDIT}```\nold mode is gone\n"
    assert patching.extract_diff(reply) == EDIT
    assert patching.extract_diff("rename from here\n\n" + EDIT) == EDIT
