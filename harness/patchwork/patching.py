"""Unified diff handling: extract a diff from a model reply, check it and apply it with git."""

import logging
import os
import posixpath
import re
import subprocess

from .workspace import Workspace, WorkspaceError

log = logging.getLogger(__name__)

_DIFF_BLOCK = re.compile(r"```(?:diff|patch|udiff)?[ \t]*\n(?P<body>.*?)```", re.DOTALL)


class PatchError(Exception):
    """Raised when a diff is missing, malformed, not allowed or does not apply."""


# Git header lines that change files in ways the ---/+++ headers don't show. Lines inside a hunk
# start with ' ', '+', '-' or a backslash, so file content never matches. Git accepts a mode only as a whole
# line; 100644 (and, for deletes, 100755) is a regular file, 120000 would be a symlink.
_NOT_PLAIN = (
    ("rename or copy", re.compile(
        r"(rename (from|to|old|new)|copy (from|to)|similarity index|dissimilarity index) "
    )),
    ("mode-change", re.compile(
        r"(old mode|new mode) |new file mode (?!100644\s*$)|deleted file mode (?!100(644|755)\s*$)"
        r"|index \S+\.\.\S+ (?!100(644|755)\s*$)"
    )),
    ("binary", re.compile(r"GIT binary patch|Binary files |Files .* and .* differ")),
)


def check_plain(patch: str) -> None:
    """Raise PatchError unless the diff only edits, creates or deletes plain text files."""
    for line in patch.split("\n"):  # only newlines, as git does
        for kind, pattern in _NOT_PLAIN:
            if pattern.match(line):
                raise PatchError(
                    f"the diff contains a {kind} line ({line.strip()[:80]!r}); only plain text edits, "
                    "creates and deletes are allowed"
                )


def extract_diff(reply: str) -> str:
    """Pull the unified diff out of a model reply (fenced or bare)."""
    match = _DIFF_BLOCK.search(reply)
    text = match.group("body") if match else reply
    start = text.find("--- ")
    if start == -1:
        raise PatchError("Reply contains no unified diff (no '--- ' header)")
    # Git headers before the first '--- ' are cut off below, so check them here: dropping a rename
    # silently would apply something else than the model asked for.
    if git_header := re.search(r"^diff --git ", text[:start], re.MULTILINE):
        check_plain(text[git_header.start():])
    patch = text[start:]
    if "\n+++ " not in patch or "\n@@" not in patch:
        raise PatchError("Diff is incomplete (needs '---', '+++' and '@@' lines)")
    if not patch.endswith("\n"):
        patch += "\n"
    return patch


def _header_paths(patch: str) -> list[str]:
    paths = []
    for line in patch.splitlines():
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t")[0].strip()
            if path != "/dev/null":
                paths.append(path)
    return paths


def _strip_level(patch: str) -> int:
    """Use -p1 when headers look like a/file and b/file, otherwise -p0."""
    paths = _header_paths(patch)
    return 1 if paths and all(p.startswith(("a/", "b/")) for p in paths) else 0


def patch_files(patch: str) -> list[str]:
    """Workspace-relative paths the patch touches."""
    level = _strip_level(patch)
    files = []
    for path in _header_paths(patch):
        clean = path.split("/", 1)[1] if level == 1 else path
        if clean not in files:
            files.append(clean)
    if not files:
        raise PatchError("Diff does not name any file")
    return files


def _validate_paths(ws: Workspace, patch: str) -> list[str]:
    check_plain(patch)
    files = patch_files(patch)
    for path in files:
        try:
            ws.resolve(path)
        except WorkspaceError as exc:
            raise PatchError(str(exc)) from exc
    # Every check above and in tools.py reads the ---/+++ headers. Git may see more: a file without
    # them (an empty create or delete), or a quoted path like "\\160ytest.ini".
    known = {posixpath.normpath(path) for path in files}
    hidden = sorted(path for path in _git_paths(ws, patch) if posixpath.normpath(path) not in known)
    if hidden:
        raise PatchError(
            f"the diff changes {', '.join(hidden)} without plain '---' and '+++' headers naming it; only plain "
            "text edits, creates and deletes are allowed"
        )
    return files


def _git_paths(ws: Workspace, patch: str) -> list[str]:
    """The files git itself would change. Empty when git can't parse the patch (it won't apply it either)."""
    proc = _run_git_apply(ws, patch, ["--numstat", "-z"])
    if proc.returncode != 0:
        return []
    return [entry.split("\t", 2)[2] for entry in proc.stdout.split("\0") if entry.count("\t") >= 2]


def _run_git_apply(ws: Workspace, patch: str, extra: list[str]) -> subprocess.CompletedProcess:
    args = ["git", "apply", f"-p{_strip_level(patch)}", "--recount", "--whitespace=nowarn", *extra]
    # Stop git from treating a parent folder (e.g. the Patchwork repo) as the repository.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(ws.root.parent)}
    try:
        return subprocess.run(
            args, input=patch, text=True, cwd=ws.root, env=env, capture_output=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PatchError(f"Could not run git apply: {exc}") from exc


def _git_apply(ws: Workspace, patch: str, check_only: bool) -> None:
    proc = _run_git_apply(ws, patch, ["--verbose", "--check"] if check_only else ["--verbose"])
    output = (proc.stdout + proc.stderr).strip()
    log.debug("git apply %s -> exit %s\n%s", "--check" if check_only else "", proc.returncode, output)
    if proc.returncode != 0:
        errors = [
            line.removeprefix("error: ")
            for line in output.splitlines()
            if line.startswith("error") and "while searching for" not in line
        ] or output.splitlines()[-3:]
        raise PatchError("Patch does not apply: " + "; ".join(errors))
    if "Skipped patch" in output:
        raise PatchError("git skipped part of the patch: " + output)


# ---------------------------------------------------------------- fallback: match hunks by content
#
# Models often write diffs that git rejects outright: wrong "@@" headers, or blank context
# lines without their leading space. The fallback ignores line numbers and looks for each
# hunk's old lines in the file. Every hunk must match exactly once, or nothing is changed.


def _parse_hunks(patch: str) -> dict[str, list[tuple[list[str], list[str]]]]:
    """Map each file to its hunks, where a hunk is (old lines, new lines)."""
    level = _strip_level(patch)
    lines = patch.splitlines()
    files: dict[str, list[tuple[list[str], list[str]]]] = {}
    current_file = None
    hunk = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old = line[4:].split("\t")[0].strip()
            new = lines[i + 1][4:].split("\t")[0].strip()
            path = new if new != "/dev/null" else old
            current_file = path.split("/", 1)[1] if level == 1 else path
            files.setdefault(current_file, [])
            hunk = None
            i += 2
            continue
        if line.startswith("@@"):
            if current_file is None:
                raise PatchError("Hunk appears before any file header")
            hunk = ([], [])
            files[current_file].append(hunk)
        elif hunk is not None:
            if line.startswith("+"):
                hunk[1].append(line[1:])
            elif line.startswith("-"):
                hunk[0].append(line[1:])
            elif line.startswith(" "):
                hunk[0].append(line[1:])
                hunk[1].append(line[1:])
            elif line == "":  # blank context line that lost its leading space
                hunk[0].append("")
                hunk[1].append("")
            # lines like "\ No newline at end of file" are ignored
        i += 1
    if not any(files.values()):
        raise PatchError("Diff has no hunks")
    return files


def _find_unique(haystack: list[str], needle: list[str], loose: bool) -> int | None:
    def norm(s: str) -> str:
        return s.rstrip() if loose else s

    target = [norm(s) for s in needle]
    hits = [
        i for i in range(len(haystack) - len(needle) + 1)
        if [norm(s) for s in haystack[i:i + len(needle)]] == target
    ]
    if len(hits) > 1:
        raise PatchError(f"A hunk matches {len(hits)} places; it is ambiguous")
    return hits[0] if hits else None


def _apply_hunks(text: str, hunks: list[tuple[list[str], list[str]]], path: str) -> str:
    ends_with_newline = text.endswith("\n") or text == ""
    lines = text.splitlines()
    for number, (old, new) in enumerate(hunks, start=1):
        # Trim blank lines at the edges of a hunk; models often add or drop them.
        while old and new and old[0].strip() == "" and new[0].strip() == "":
            old, new = old[1:], new[1:]
        while old and new and old[-1].strip() == "" and new[-1].strip() == "":
            old, new = old[:-1], new[:-1]
        if not old:
            raise PatchError(f"Hunk {number} for {path} has no lines to locate")
        index = _find_unique(lines, old, loose=False)
        if index is None:
            index = _find_unique(lines, old, loose=True)
        if index is None:
            raise PatchError(f"Hunk {number} for {path} does not match the file")
        lines[index:index + len(old)] = new
    return "\n".join(lines) + ("\n" if ends_with_newline else "")


def _fuzzy_results(ws: Workspace, patch: str) -> dict[str, str]:
    """New content for every file, or PatchError. Writes nothing."""
    results = {}
    for path, hunks in _parse_hunks(patch).items():
        target = ws.resolve(path)
        if not target.exists():
            raise PatchError(f"{path} does not exist")
        results[path] = _apply_hunks(target.read_text(encoding="utf-8"), hunks, path)
    return results


# ---------------------------------------------------------------- public API


def check_patch(ws: Workspace, patch: str) -> str:
    """Raise PatchError unless the whole patch applies. Changes nothing.

    Returns the method that will be used: "git apply" or "content match".
    """
    _validate_paths(ws, patch)
    try:
        _git_apply(ws, patch, check_only=True)
        return "git apply"
    except PatchError as git_error:
        log.info("git apply rejected the patch (%s); trying content match", git_error)
        try:
            _fuzzy_results(ws, patch)
        except PatchError as fuzzy_error:
            raise PatchError(f"{git_error}; content match also failed: {fuzzy_error}") from fuzzy_error
        return "content match"


def apply_patch(ws: Workspace, patch: str) -> str:
    """Check, then apply all-or-nothing. Returns the method used."""
    method = check_patch(ws, patch)
    if method == "git apply":
        _git_apply(ws, patch, check_only=False)
    else:
        results = _fuzzy_results(ws, patch)  # compute everything before writing anything
        for path, content in results.items():
            ws.write(path, content)
    log.info("Patch applied with %s to %s", method, ", ".join(patch_files(patch)))
    return method
