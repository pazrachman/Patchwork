"""Unit tests for the harness itself (no model calls)."""

import pytest

from patchwork.whole_file import ReplyFormatError, parse_reply
from patchwork.workspace import Workspace, WorkspaceError


def test_parse_reply_extracts_path_and_code():
    reply = "FILE: cost_calc.py\n```python\nprint('hi')\n```\n"
    assert parse_reply(reply) == ("cost_calc.py", "print('hi')\n")


def test_parse_reply_ignores_text_around_the_answer():
    reply = "Sure! Here it is.\nFILE: a.py\n```\nx = 1\n```\nHope this helps."
    assert parse_reply(reply) == ("a.py", "x = 1\n")


def test_parse_reply_without_file_line_fails():
    with pytest.raises(ReplyFormatError):
        parse_reply("```python\nprint(1)\n```")


def test_workspace_blocks_paths_outside(tmp_path):
    ws = Workspace(tmp_path)
    for bad in ["../secret.py", "/etc/passwd", ".env", ".git/config", ""]:
        with pytest.raises(WorkspaceError):
            ws.resolve(bad)


def test_workspace_write_and_read(tmp_path):
    ws = Workspace(tmp_path)
    ws.write("pkg/main.py", "x = 1\n")
    assert ws.read("pkg/main.py") == "x = 1\n"
    assert ws.source_files() == ["pkg/main.py"]
