"""Milestone 2 edit mode: the model returns only a unified diff."""

SYSTEM_PROMPT = """You are Patchwork, a coding assistant that edits Python files.
Reply with ONLY a unified diff inside a ```diff fenced block. Do not return the whole file.

Format:
```diff
--- a/<path>
+++ b/<path>
@@ -<start>,<count> +<start>,<count> @@
 <unchanged context line>
-<removed line>
+<added line>
 <unchanged context line>
```

Rules:
- Copy context lines EXACTLY from the file, including indentation and blank lines.
- Keep about 3 unchanged context lines before and after each change.
- Context lines start with one space, removed lines with '-', added lines with '+'.
- Use English names and comments.
"""


def build_messages(request: str, path: str, content: str) -> list[dict]:
    user_text = (
        f"Request:\n{request}\n\n"
        f"Current contents of {path}:\n```python\n{content}```\n\n"
        f"Return a unified diff for {path}."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
