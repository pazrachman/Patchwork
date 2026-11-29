"""Milestone 2 tests: diffs, safety checks and the comparison (no real model calls)."""

import pytest

from patchwork.compare import run_comparison
from patchwork.edits import StaleFileError, apply_proposal, propose_edit
from patchwork.llm import ChatResult
from patchwork.patching import PatchError, apply_patch, extract_diff, patch_files
from patchwork.workspace import Workspace

ORIGINAL = "def total(a, b):\n    return a + b\n\n\nprint(total(1, 2))\n"

GOOD_DIFF = """--- a/calc.py
+++ b/calc.py
@@ -1,5 +1,5 @@
 def total(a, b):
-    return a + b
+    return (a + b) * 2


 print(total(1, 2))
"""

BAD_DIFF = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def total(x, y):
-    return x - y
+    return 0
"""


@pytest.fixture
def ws(tmp_path):
    tmp_path = tmp_path / "workspace"
    tmp_path.mkdir()
    workspace = Workspace(tmp_path)
    workspace.write("calc.py", ORIGINAL)
    return workspace


def fake_chat(*replies):
    """Return a chat function that answers with the given replies, in order."""
    answers = iter(replies)

    def _chat(messages, model):
        return ChatResult(next(answers), model, 50, 10, 0.0001, 0.1, 1)

    return _chat


def test_extract_diff_from_fenced_reply():
    reply = f"Here you go:\n```diff\n{GOOD_DIFF}```\nDone."
    assert extract_diff(reply) == GOOD_DIFF
    assert patch_files(GOOD_DIFF) == ["calc.py"]


def test_extract_diff_rejects_plain_code():
    with pytest.raises(PatchError):
        extract_diff("```python\nprint(1)\n```")


def test_good_patch_applies(ws):
    apply_patch(ws, GOOD_DIFF)
    assert "(a + b) * 2" in ws.read("calc.py")


def test_bad_patch_leaves_file_intact(ws):
    with pytest.raises(PatchError):
        apply_patch(ws, BAD_DIFF)
    assert ws.read("calc.py") == ORIGINAL


def test_patch_outside_workspace_is_rejected(ws):
    evil = GOOD_DIFF.replace("a/calc.py", "a/../evil.py").replace("b/calc.py", "b/../evil.py")
    with pytest.raises(PatchError):
        apply_patch(ws, evil)


def test_stale_file_is_not_patched(ws):
    proposal = propose_edit(ws, "m", "double it", "calc.py", "diff", chat_fn=fake_chat(GOOD_DIFF))
    assert proposal.ok
    ws.write("calc.py", ORIGINAL + "# edited by the user meanwhile\n")
    with pytest.raises(StaleFileError):
        apply_proposal(ws, proposal)
    assert ws.read("calc.py").endswith("meanwhile\n")


def test_diff_mode_retries_after_bad_patch(ws):
    proposal = propose_edit(ws, "m", "double it", "calc.py", "diff", chat_fn=fake_chat(BAD_DIFF, GOOD_DIFF))
    assert proposal.ok
    assert proposal.usage.calls == 2
    assert proposal.usage.output_tokens == 20
    apply_proposal(ws, proposal)
    assert "(a + b) * 2" in ws.read("calc.py")


def test_diff_mode_gives_up_after_max_attempts(ws):
    proposal = propose_edit(ws, "m", "x", "calc.py", "diff", max_attempts=2, chat_fn=fake_chat(BAD_DIFF, BAD_DIFF))
    assert not proposal.ok
    assert ws.read("calc.py") == ORIGINAL


def test_missing_cost_is_unavailable(ws):
    def chat_without_cost(messages, model):
        return ChatResult(GOOD_DIFF, model, 50, 10, None, 0.1, 1)

    proposal = propose_edit(ws, "m", "x", "calc.py", "diff", chat_fn=chat_without_cost)
    assert proposal.usage.cost is None


def test_comparison_runs_both_modes(ws, tmp_path):
    whole_reply = "FILE: calc.py\n```python\n" + ORIGINAL.replace("a + b", "(a + b) * 2") + "```"
    rows = run_comparison(
        ws, "m", "double it", "calc.py", tmp_path / "compare",
        test_command="python3 calc.py", expect="6",
        chat_fn=fake_chat(whole_reply, GOOD_DIFF),
    )
    assert [(r.mode, r.edit, r.test.status) for r in rows] == [("whole", "applied", "PASS"), ("diff", "applied", "PASS")]
    assert ws.read("calc.py") == ORIGINAL  # the real workspace is untouched


# Diffs that git rejects but the content-match fallback can apply.
WRONG_HEADER_DIFF = """--- a/calc.py
+++ b/calc.py
@@ ... @@
 def total(a, b):
-    return a + b
+    return (a + b) * 2
"""

BLANK_LINES_WITHOUT_SPACE = """--- a/calc.py
+++ b/calc.py
@@ -2,4 +2,4 @@
     return a + b


-print(total(1, 2))
+print(total(10, 20))
"""


def test_fallback_handles_bad_hunk_header(ws):
    assert apply_patch(ws, WRONG_HEADER_DIFF) == "content match"
    assert "(a + b) * 2" in ws.read("calc.py")


def test_fallback_handles_blank_lines_without_space(ws):
    assert apply_patch(ws, BLANK_LINES_WITHOUT_SPACE) in ("git apply", "content match")
    assert ws.read("calc.py").endswith("print(total(10, 20))\n")


def test_ambiguous_hunk_is_rejected(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.write("dup.py", "x = 1\ny = 2\nx = 1\n")
    diff = "--- a/dup.py\n+++ b/dup.py\n@@ ... @@\n-x = 1\n+x = 9\n"
    with pytest.raises(PatchError):
        apply_patch(workspace, diff)
    assert workspace.read("dup.py") == "x = 1\ny = 2\nx = 1\n"


def test_git_apply_is_preferred(ws):
    assert apply_patch(ws, GOOD_DIFF) == "git apply"
