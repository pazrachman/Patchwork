"""Milestone 1 edit mode: the model returns the entire file every time."""

import re

SYSTEM_PROMPT = """You are Patchwork, a coding assistant that writes Python programs.
You work on exactly ONE source file.

Reply in exactly this format and nothing else:

FILE: <relative path, e.g. cost_calc.py>
```python
<the complete contents of the file>
```

Rules:
- Always return the WHOLE file, never a partial snippet.
- The program must be runnable with `python <file>`.
- Use English names and comments.
"""

_FILE_LINE = re.compile(r"^FILE:\s*(?P<path>\S+)\s*$", re.MULTILINE)
_CODE_BLOCK = re.compile(r"```[a-zA-Z0-9_+-]*\n(?P<code>.*?)```", re.DOTALL)


class ReplyFormatError(Exception):
    """Raised when the model reply does not follow the expected format."""


def build_messages(request: str, current_path: str | None, current_content: str | None) -> list[dict]:
    if current_path is None:
        user_text = f"Request:\n{request}\n\nThere is no file yet. Create it."
    else:
        user_text = (
            f"Request:\n{request}\n\n"
            f"Current contents of {current_path}:\n```python\n{current_content}```\n\n"
            f"Return the full updated file, keeping the path {current_path}."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def parse_reply(reply: str) -> tuple[str, str]:
    """Extract (path, content) from a model reply."""
    file_match = _FILE_LINE.search(reply)
    if not file_match:
        raise ReplyFormatError("Reply has no 'FILE: <path>' line")
    code_match = _CODE_BLOCK.search(reply, file_match.end())
    if not code_match:
        raise ReplyFormatError("Reply has no fenced code block after the FILE line")
    content = code_match.group("code")
    if not content.strip():
        raise ReplyFormatError("Code block is empty")
    if not content.endswith("\n"):
        content += "\n"
    return file_match.group("path"), content
