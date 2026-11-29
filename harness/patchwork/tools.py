"""Tools the model can call natively: read_file and apply_diff.

execute_tool never raises. Every problem becomes an error string the model can read and act on.
"""

import json
import logging
from typing import Callable

from . import patching
from .edits import file_hash
from .patching import PatchError
from .tracing import tool
from .workspace import Workspace, WorkspaceError

log = logging.getLogger(__name__)

MAX_READ_BYTES = 200_000  # keep huge files from flooding the context window

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace and return its full contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace root, e.g. 'src/app.py'.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_diff",
            "description": (
                "Change files by applying a unified diff. Use '--- a/<path>' and '+++ b/<path>' "
                "headers with paths relative to the workspace root, '@@' hunk headers, and enough "
                "unchanged context lines to locate each change. The whole diff applies or nothing does."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "diff": {"type": "string", "description": "The unified diff to apply."}
                },
                "required": ["diff"],
                "additionalProperties": False,
            },
        },
    },
]

# name -> required string arguments
_REQUIRED_ARGS = {"read_file": ("path",), "apply_diff": ("diff",)}

Approver = Callable[[str], bool]

DECLINED = "The user declined this change. No files were changed."


def is_success(output: str) -> bool:
    """True when a tool output reports success (not an error or a declined change)."""
    return not output.startswith("Error") and output != DECLINED


# Workspace-relative path -> sha256 of the content the model last saw (read or wrote).
ReadHashes = dict[str, str]


def _parse_arguments(name: str, arguments_json: str | None) -> dict:
    """Parse and validate tool arguments. Raises ValueError with a message for the model."""
    if arguments_json is None or (isinstance(arguments_json, str) and not arguments_json.strip()):
        args = {}
    elif isinstance(arguments_json, dict):  # some providers send an object instead of a string
        args = arguments_json
    else:
        try:
            args = json.loads(arguments_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"arguments are not valid JSON ({exc})") from exc
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")
    for key in _REQUIRED_ARGS[name]:
        if key not in args:
            raise ValueError(f"missing required argument '{key}'")
        if not isinstance(args[key], str) or not args[key].strip():
            raise ValueError(f"argument '{key}' must be a non-empty string")
    return args


def _read_file(ws: Workspace, path: str, read_hashes: ReadHashes | None) -> str:
    try:
        target = ws.resolve(path)
    except WorkspaceError as exc:
        return f"Error: {exc}"
    if not target.exists():
        return f"Error: file not found: {path}"
    if not target.is_file():
        return f"Error: not a file: {path}"
    size = target.stat().st_size
    if size > MAX_READ_BYTES:
        return f"Error: {path} is too large to read ({size} bytes, limit {MAX_READ_BYTES})"
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: {path} is not a UTF-8 text file"
    except OSError as exc:
        return f"Error: could not read {path}: {exc}"
    if read_hashes is not None:
        read_hashes[ws.relative(target)] = file_hash(text)
    return text


def _current_hash(ws: Workspace, rel: str) -> str | None:
    target = ws.resolve(rel)
    return file_hash(target.read_text(encoding="utf-8")) if target.is_file() else None


def _check_seen(ws: Workspace, files: list[str], read_hashes: ReadHashes) -> str | None:
    """Return an error message unless every existing file in the diff was read and is unchanged."""
    for rel in files:
        current = _current_hash(ws, rel)
        if current is None:
            continue  # a new file: there is nothing to have read
        if rel not in read_hashes:
            return f"{rel} has not been read. Call read_file on it before editing it."
        if read_hashes[rel] != current:
            return f"{rel} changed since you last read it. Call read_file on it again, then redo the edit."
    return None


def _apply_diff(ws: Workspace, diff: str, approve: Approver, read_hashes: ReadHashes | None) -> str:
    try:
        patch = patching.extract_diff(diff)  # tolerates ``` fences, adds the final newline
        files = [ws.relative(ws.resolve(f)) for f in patching.patch_files(patch)]
    except (PatchError, WorkspaceError) as exc:
        return f"Error: patch rejected: {exc}. No files were changed."
    if read_hashes is not None and (problem := _check_seen(ws, files, read_hashes)):
        return f"Error: patch refused: {problem} No files were changed."
    try:
        patching.check_patch(ws, patch)  # don't ask the user to approve a diff that can't apply
    except PatchError as exc:
        return f"Error: patch rejected: {exc}. No files were changed."

    try:
        accepted = approve(patch)
    except Exception as exc:  # an approver bug must not crash the loop
        log.exception("Approval callback failed")
        return f"Error: approval failed ({exc}). No files were changed."
    if not accepted:
        return DECLINED

    # The files may have changed while the user was deciding.
    if read_hashes is not None and (problem := _check_seen(ws, files, read_hashes)):
        return f"Error: patch refused: {problem} No files were changed."
    try:
        method = patching.apply_patch(ws, patch)
    except (PatchError, WorkspaceError, OSError) as exc:
        return f"Error: patch rejected: {exc}. No files were changed."

    if read_hashes is not None:
        # The model knows what it wrote, so it may edit again without re-reading.
        for rel in files:
            new_hash = _current_hash(ws, rel)
            if new_hash is None:
                read_hashes.pop(rel, None)  # deleted
            else:
                read_hashes[rel] = new_hash
    return f"Patch applied to {', '.join(files)} (via {method})."


@tool(name="tool_call")
def execute_tool(
    ws: Workspace,
    name: str,
    arguments_json: str | None,
    approve: Approver,
    read_hashes: ReadHashes | None = None,
) -> str:
    """Run one tool call and return the text to send back to the model. Never raises.

    When read_hashes is given, read_file records what the model saw and apply_diff refuses to
    edit an existing file that was never read or that changed since. None disables the check.
    """
    try:
        if name not in _REQUIRED_ARGS:
            known = ", ".join(_REQUIRED_ARGS)
            return f"Error: unknown tool '{name}'. Available tools: {known}."
        try:
            args = _parse_arguments(name, arguments_json)
        except ValueError as exc:
            return f"Error: invalid arguments for {name}: {exc}"
        if name == "read_file":
            return _read_file(ws, args["path"], read_hashes)
        return _apply_diff(ws, args["diff"], approve, read_hashes)
    except Exception as exc:  # last line of defence: report, don't crash
        log.exception("Tool %s failed unexpectedly", name)
        return f"Error: {name} failed unexpectedly: {exc}"
