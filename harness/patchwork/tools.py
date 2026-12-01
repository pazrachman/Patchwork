"""Tools the model can call natively: list_files, search, semantic_search, read_file, read_lines,
apply_diff and run_tests.

execute_tool never raises. Every problem becomes an error string the model can read and act on.
"""

import hashlib
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from . import patching, sandbox, semantic
from .edits import file_hash
from .patching import PatchError
from .sandbox import TestRun
from .tracing import tool
from .workspace import Workspace, WorkspaceError, is_binary, is_protected_file, is_test_file

log = logging.getLogger(__name__)

MAX_READ_BYTES = 200_000  # keep huge files from flooding the context window
MAX_LINES_FILE_BYTES = 5_000_000  # read_lines may open bigger files, since it returns only a range
MAX_READ_LINES = 2000  # lines returned by one read_lines call
MAX_LIST_FILES = 500  # files listed by one list_files call
MAX_SEARCH_HITS = 50
MAX_HIT_CHARS = 200  # a matching line is cut to this many characters
SEMANTIC_RESULTS = 5  # chunks returned by one semantic_search call
RG_COMMAND = "rg"  # ripgrep; a module constant so tests can point it elsewhere
RG_TIMEOUT = 30

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List the files under a folder of the workspace, recursively, as paths relative to the "
                "workspace root with their line counts. Secrets, VCS data, caches and binary files are "
                "never listed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Folder relative to the workspace root. Default '.' (the whole workspace).",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                f"Search the workspace's text files for a pattern. Returns up to {MAX_SEARCH_HITS} matching "
                "lines as 'path:line: text', one per line, and says when results were cut."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Text to look for (case-sensitive)."},
                    "path": {
                        "type": "string",
                        "description": "Folder or file to search, relative to the workspace root. Default '.'.",
                    },
                    "regex": {
                        "type": "boolean",
                        "description": "Treat pattern as a regular expression. Default false (plain text).",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Find program code (Python, not tests) by meaning rather than exact text, e.g. 'where is the discount applied'. "
                f"Returns the {SEMANTIC_RESULTS} most similar functions, methods, classes or module-level "
                "blocks as 'path:start-end name (score)' lines, best first; scores are cosine similarity "
                "(higher is closer). Then read the ranges you need with read_lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What you are looking for, in plain words."}
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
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
            "name": "read_lines",
            "description": (
                "Read a range of lines from a text file. Each line is prefixed with its line number and "
                "': ' (the prefix is not part of the file; leave it out of diffs). The range is clamped "
                f"to the file length; at most {MAX_READ_LINES} lines per call. Counts as reading the file "
                "for apply_diff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace root."},
                    "start": {"type": "integer", "description": "First line to return (1-based)."},
                    "end": {"type": "integer", "description": "Last line to return (inclusive)."},
                },
                "required": ["path", "start", "end"],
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
                "unchanged context lines to locate each change. The whole diff applies or nothing does. "
                "After a successful edit the test suite runs automatically and the result is included. "
                "Test files (tests/, test_*.py, *_test.py, conftest.py) and test configuration (pytest.ini, "
                ".pytest.ini, pytest.toml, .pytest.toml, setup.cfg, tox.ini, pyproject.toml) are protected and "
                "cannot be edited or created. Only plain text edits, creates and deletes are allowed: no "
                "rename, copy, mode-change or binary lines."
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
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run the project's unit tests (pytest) on the current workspace files in an isolated "
                "sandbox and report passed/failed counts, failing tests with their messages, and output."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

# name -> required string arguments
_REQUIRED_ARGS = {
    "list_files": (),
    "search": ("pattern",),
    "semantic_search": ("query",),
    "read_file": ("path",),
    "read_lines": ("path",),
    "apply_diff": ("diff",),
    "run_tests": (),
}
_OPTIONAL_STR_ARGS = {"list_files": ("path",), "search": ("path",)}
_INT_ARGS = {"read_lines": ("start", "end")}  # required integers
_BOOL_ARGS = {"search": ("regex",)}  # optional booleans

Approver = Callable[[str], bool]

DECLINED = "The user declined this change. No files were changed."


def is_success(output: str) -> bool:
    """True when a tool output reports success (not an error or a declined change)."""
    return not output.startswith("Error") and output != DECLINED


TestRunHandler = Callable[[TestRun], None]
TestRunner = Callable[[Workspace, float], TestRun]

PATCH_APPLIED = "Patch applied"  # start of every successful apply_diff result

DEFAULT_TEST_TIMEOUT = 60.0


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
    for key in _OPTIONAL_STR_ARGS.get(name, ()):
        if args.get(key) is None:
            args[key] = "."
        elif not isinstance(args[key], str):
            raise ValueError(f"argument '{key}' must be a string")
        elif not args[key].strip():
            args[key] = "."
    for key in _INT_ARGS.get(name, ()):
        if key not in args:
            raise ValueError(f"missing required argument '{key}'")
        value = args[key]
        if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
            value = int(value)  # some models send numbers as strings
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"argument '{key}' must be an integer")
        args[key] = value
    for key in _BOOL_ARGS.get(name, ()):
        value = args.get(key, False)
        if value is None:
            value = False
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            value = value.strip().lower() == "true"
        if not isinstance(value, bool):
            raise ValueError(f"argument '{key}' must be true or false")
        args[key] = value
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


def _split_lines(text: str) -> list[str]:
    """Lines as ripgrep numbers them: split on newlines only, without line endings."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _count_lines(path: Path) -> int:
    data = path.read_bytes()
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def _list_files(ws: Workspace, path: str) -> str:
    try:
        start = ws.resolve(path, allow_root=True)
    except WorkspaceError as exc:
        return f"Error: {exc}"
    if not start.exists():
        return f"Error: folder not found: {path}"
    lines = []
    for rel in ws.walk_files(start):
        try:
            count = _count_lines(ws.root / rel)
        except OSError:
            continue
        lines.append(f"{rel} ({count} line{'s' if count != 1 else ''})")
    if not lines:
        return f"No files found under {path}."
    total = len(lines)
    if total > MAX_LIST_FILES:
        lines = lines[:MAX_LIST_FILES]
        lines.append(f"(list cut: showing the first {MAX_LIST_FILES} of {total} files; list a subfolder)")
    return "\n".join(lines)


def _read_lines(ws: Workspace, path: str, start: int, end: int, read_hashes: ReadHashes | None) -> str:
    try:
        target = ws.resolve(path)
    except WorkspaceError as exc:
        return f"Error: {exc}"
    if not target.exists():
        return f"Error: file not found: {path}"
    if not target.is_file():
        return f"Error: not a file: {path}"
    size = target.stat().st_size
    if size > MAX_LINES_FILE_BYTES:
        return f"Error: {path} is too large to read ({size} bytes, limit {MAX_LINES_FILE_BYTES})"
    if is_binary(target):
        return f"Error: {path} is a binary file"
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: {path} is not a UTF-8 text file"
    except OSError as exc:
        return f"Error: could not read {path}: {exc}"
    if end < start:
        return f"Error: end ({end}) is before start ({start})"
    rel = ws.relative(target)
    lines = _split_lines(text)
    total = len(lines)
    if read_hashes is not None:
        read_hashes[rel] = file_hash(text)  # the whole file, so a later edit can check it
    if total == 0:
        return f"({rel} is empty: 0 lines)"
    first = max(1, start)
    if first > total:
        return f"Error: start line {start} is past the end of {rel} ({total} lines)"
    last = min(end, total, first + MAX_READ_LINES - 1)
    body = [f"{n}: {lines[n - 1]}" for n in range(first, last + 1)]
    note = f"(lines {first}-{last} of {total} in {rel})"
    if last < min(end, total):
        note = f"(lines {first}-{last} of {total} in {rel}; at most {MAX_READ_LINES} lines per call)"
    return "\n".join(body + [note])


class SearchError(Exception):
    """ripgrep could not run or failed; the pure-Python search takes over."""


Hit = tuple[str, int, str]  # path, line number, line text


def _search_python(ws: Workspace, files: list[str], pattern: str, regex: bool) -> list[Hit]:
    matcher = re.compile(pattern) if regex else None
    hits = []
    for rel in files:
        try:
            text = (ws.root / rel).read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue
        for n, line in enumerate(_split_lines(text), start=1):
            if (matcher.search(line) if matcher else pattern in line):
                hits.append((rel, n, line))
    return hits


def _find_rg() -> str | None:
    return shutil.which(RG_COMMAND)


def _search_rg(rg: str, ws: Workspace, files: list[str], pattern: str, regex: bool) -> list[Hit]:
    """Run ripgrep on exactly the files the Python search would read, so both see the same set."""
    base = [
        rg, "--no-config", "--no-heading", "--with-filename", "--line-number", "--color", "never",
        "--null", "--no-messages", "--text",
    ]
    if not regex:
        base.append("--fixed-strings")
    base += ["-e", pattern, "--"]
    order = {rel: i for i, rel in enumerate(files)}
    hits = []
    for i in range(0, len(files), 500):  # stay well under the command-line length limit
        try:
            proc = subprocess.run(
                base + files[i : i + 500], cwd=ws.root, capture_output=True, timeout=RG_TIMEOUT
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SearchError(str(exc)) from exc
        if proc.returncode not in (0, 1):  # 1 means no matches
            raise SearchError(proc.stderr.decode("utf-8", errors="replace").strip() or f"exit {proc.returncode}")
        for raw in proc.stdout.decode("utf-8", errors="replace").split("\n"):
            if not raw:
                continue
            rel, sep, rest = raw.partition("\0")
            number, sep2, line = rest.partition(":")
            if not sep or not sep2 or not number.isdigit() or rel not in order:
                raise SearchError(f"unexpected ripgrep output: {raw[:100]!r}")
            hits.append((rel, int(number), line.removesuffix("\r")))
    hits.sort(key=lambda hit: (order[hit[0]], hit[1]))
    return hits


SEARCH_CUT_NOTE = "(results cut: showing the first {shown} of {total} matches; narrow the pattern or the path)"


def find_hits(ws: Workspace, files: list[str], pattern: str, regex: bool = False, use_rg: bool = True) -> list[Hit]:
    """Every matching line in files: with ripgrep when it is installed, otherwise in Python."""
    rg = _find_rg() if use_rg else None
    if rg and files:
        try:
            return _search_rg(rg, ws, files, pattern, regex)
        except SearchError as exc:
            log.warning("ripgrep failed, using the Python search instead: %s", exc)
    return _search_python(ws, files, pattern, regex)


def _search(ws: Workspace, pattern: str, path: str, regex: bool, use_rg: bool = True) -> str:
    if "\n" in pattern or "\r" in pattern:
        return "Error: the pattern must be a single line"
    if regex:
        try:
            re.compile(pattern)
        except re.error as exc:
            return f"Error: invalid regular expression {pattern!r}: {exc}"
    try:
        start = ws.resolve(path, allow_root=True)
    except WorkspaceError as exc:
        return f"Error: {exc}"
    if not start.exists():
        return f"Error: path not found: {path}"
    hits = find_hits(ws, list(ws.walk_files(start)), pattern, regex, use_rg)
    if not hits:
        return f"No matches for {pattern!r} in {path}."
    lines = [f"{rel}:{n}: {_cut(text)}" for rel, n, text in hits[:MAX_SEARCH_HITS]]
    if len(hits) > MAX_SEARCH_HITS:
        lines.append(SEARCH_CUT_NOTE.format(shown=MAX_SEARCH_HITS, total=len(hits)))
    return "\n".join(lines)


def _cut(text: str) -> str:
    text = text.rstrip()
    return text if len(text) <= MAX_HIT_CHARS else text[:MAX_HIT_CHARS] + "..."


def _semantic_search(ws: Workspace, query: str) -> str:
    try:
        results = semantic.get_index(ws).search(query, k=SEMANTIC_RESULTS)
    except Exception as exc:  # e.g. the model could not be downloaded or loaded
        log.exception("semantic_search failed")
        return f"Error: semantic search is unavailable ({exc}). Use search instead."
    if not results:
        return "No Python code found in the workspace."
    return "\n".join(r.line() for r in results)


def search_hit_count(output: str) -> int:
    """The number of matches a search result reports (for display)."""
    if output.startswith(("No matches", "Error")):
        return 0
    if cut := re.search(r"showing the first \d+ of (\d+) matches", output):
        return int(cut.group(1))
    return len(output.splitlines())


def default_test_runner(ws: Workspace, timeout: float) -> TestRun:
    """The real runner: the Docker sandbox. Unit tests replace this so they never need Docker."""
    return sandbox.run_tests(ws, timeout)


def test_file_hashes(ws: Workspace) -> dict[str, str]:
    """sha256 of every protected file (tests and test configuration) in the workspace, by workspace-relative path."""
    hashes = {}
    for rel in ws.walk_files(skip_binary=False):
        if is_protected_file(rel):
            hashes[rel] = hashlib.sha256((ws.root / rel).read_bytes()).hexdigest()
    return hashes


test_file_hashes.__test__ = False  # pytest: a helper, not a test


def changed_test_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Test files added, removed or modified between two snapshots."""
    return sorted(rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel))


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
            return f"{rel} has not been read. Call read_file or read_lines on it before editing it."
        if read_hashes[rel] != current:
            return f"{rel} changed since you last read it. Read it again, then redo the edit."
    return None


def _apply_diff(
    ws: Workspace,
    diff: str,
    approve: Approver,
    read_hashes: ReadHashes | None,
    test_timeout: float,
    on_test_run: TestRunHandler | None,
    test_runner: TestRunner | None,
) -> str:
    try:
        patch = patching.extract_diff(diff)  # tolerates ``` fences, adds the final newline
        files = [ws.relative(ws.resolve(f)) for f in patching.patch_files(patch)]
    except (PatchError, WorkspaceError) as exc:
        return f"Error: patch rejected: {exc}. No files were changed."
    protected = [rel for rel in files if is_protected_file(rel)]
    if protected:
        log.warning("Refused a diff touching protected files: %s", ", ".join(protected))
        kind = "test file" if any(is_test_file(rel) for rel in protected) else "test configuration file"
        return (
            f"Error: patch refused: {', '.join(protected)} is a protected {kind}. The tests define "
            "the correct behavior: fix the program so they pass, and do not change the tests or how they run. "
            "No files were changed."
        )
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
    applied = f"{PATCH_APPLIED} to {', '.join(files)} (via {method})."

    # The harness checks every edit itself; the model doesn't have to ask.
    run = _run_and_report(ws, test_timeout, on_test_run, test_runner)
    return f"{applied}\nTests after this edit:\n{format_test_run(run)}"


def format_test_run(run: TestRun) -> str:
    """What the model sees after run_tests: summary, failures, exit status and trimmed output."""
    exit_text = f"exit code {run.exit_code}" if run.exit_code is not None else "no exit code"
    if run.status == "passed":
        lines = [f"All tests passed: {run.summary} ({exit_text})."]
    elif run.status == "failed":
        lines = [f"Tests failed: {run.summary} ({exit_text})."]
    elif run.status == "no tests":
        lines = [f"No tests ran: {run.reason} ({exit_text})."]
    else:  # error / timeout: the tests could not give an answer
        lines = [f"Error: tests could not run ({run.status}): {run.reason} ({exit_text})."]
    if run.failures:
        lines.append("Failing tests:")
        lines += [f"- {f.name}: {f.message}" if f.message else f"- {f.name}" for f in run.failures]
    if run.output:
        lines += ["Output (trimmed):", run.output]
    return "\n".join(lines)


def _run_and_report(
    ws: Workspace, timeout: float, on_test_run: TestRunHandler | None, test_runner: TestRunner | None
) -> TestRun:
    run = (test_runner or default_test_runner)(ws, timeout)
    if on_test_run is not None:
        try:
            on_test_run(run)
        except Exception:  # a display bug must not hide the result from the model
            log.exception("on_test_run callback failed")
    return run


@tool(name="tool_call")
def execute_tool(
    ws: Workspace,
    name: str,
    arguments_json: str | None,
    approve: Approver,
    read_hashes: ReadHashes | None = None,
    test_timeout: float = DEFAULT_TEST_TIMEOUT,
    on_test_run: TestRunHandler | None = None,
    test_runner: TestRunner | None = None,
) -> str:
    """Run one tool call and return the text to send back to the model. Never raises.

    When read_hashes is given, read_file and read_lines record what the model saw (the hash of
    the whole file) and apply_diff refuses to edit an existing file that was never read or that
    changed since. None disables the check. list_files and search only show files that
    Workspace.walk_files allows, the same exclusions Workspace.resolve enforces.
    run_tests, and every successful apply_diff, run the workspace's tests with test_runner
    (default: the Docker sandbox); on_test_run receives each full TestRun for display. apply_diff
    refuses to touch protected test files and test configuration.
    """
    try:
        if name not in _REQUIRED_ARGS:
            known = ", ".join(_REQUIRED_ARGS)
            return f"Error: unknown tool '{name}'. Available tools: {known}."
        try:
            args = _parse_arguments(name, arguments_json)
        except ValueError as exc:
            return f"Error: invalid arguments for {name}: {exc}"
        if name == "list_files":
            return _list_files(ws, args["path"])
        if name == "search":
            return _search(ws, args["pattern"], args["path"], args["regex"])
        if name == "semantic_search":
            return _semantic_search(ws, args["query"])
        if name == "read_file":
            return _read_file(ws, args["path"], read_hashes)
        if name == "read_lines":
            return _read_lines(ws, args["path"], args["start"], args["end"], read_hashes)
        if name == "run_tests":
            return format_test_run(_run_and_report(ws, test_timeout, on_test_run, test_runner))
        return _apply_diff(ws, args["diff"], approve, read_hashes, test_timeout, on_test_run, test_runner)
    except Exception as exc:  # last line of defence: report, don't crash
        log.exception("Tool %s failed unexpectedly", name)
        return f"Error: {name} failed unexpectedly: {exc}"
