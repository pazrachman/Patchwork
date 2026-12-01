"""The workspace is the only folder the model is allowed to read or change.

The exclusion rules live here, in one place: Workspace.resolve refuses excluded paths and
Workspace.walk_files never yields them, so every tool that goes through either one agrees.
"""

import os
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Iterator

# Folders and files the model must never see or touch (exact names, at any depth).
IGNORED_NAMES = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".patchwork",
    ".mypy_cache", ".ruff_cache", ".tox", ".nox", ".DS_Store",
}

# Name patterns for secrets and generated files (matched against each path part).
IGNORED_PATTERNS = (".env*", "*.pyc", "*.pyo", "*.egg-info", ".coverage", ".coverage.*")

BINARY_SNIFF_BYTES = 8192


class WorkspaceError(Exception):
    """Raised when a path points outside the workspace or at a forbidden file."""


def is_ignored_name(name: str) -> bool:
    """True for a single file or folder name the model must never see."""
    return name in IGNORED_NAMES or any(fnmatch(name, pattern) for pattern in IGNORED_PATTERNS)


def is_ignored(rel_parts) -> bool:
    """True when any part of a workspace-relative path is excluded."""
    return any(is_ignored_name(part) for part in rel_parts)


def is_test_file(rel: str) -> bool:
    """Protected test files: anything under a tests/ folder, test_*.py, *_test.py, conftest.py."""
    path = PurePosixPath(rel)
    name = path.name
    return (
        "tests" in path.parts[:-1]
        or name == "conftest.py"
        or (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")))
    )


# Files that decide how pytest runs (conftest.py is already a test file). Editing one could hide
# failing tests as surely as editing a test.
TEST_CONFIG_NAMES = {
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "setup.cfg", "tox.ini", "conftest.py",
    "pyproject.toml",
}


def is_test_config(rel: str) -> bool:
    """Protected test configuration, in any folder (any letter case, for file systems that ignore it)."""
    return PurePosixPath(rel).name.lower() in TEST_CONFIG_NAMES


def is_protected_file(rel: str) -> bool:
    """Files the model may read but never change: test files and test configuration."""
    return is_test_file(rel) or is_test_config(rel)


def is_binary(path: Path) -> bool:
    """A file is treated as binary when its first bytes contain a NUL byte (or it can't be read)."""
    try:
        with path.open("rb") as handle:
            return b"\0" in handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return True


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"Workspace folder does not exist: {self.root}")

    def resolve(self, relative_path: str, allow_root: bool = False) -> Path:
        """Turn a path from the model into a safe absolute path inside the workspace.

        allow_root lets "." name the workspace itself (for listing and searching folders).
        """
        if not relative_path or not relative_path.strip():
            raise WorkspaceError("Empty file path")
        candidate = (self.root / relative_path.strip()).resolve()
        if candidate == self.root:
            if allow_root:
                return candidate
            raise WorkspaceError(f"Path is outside the workspace: {relative_path}")
        if not candidate.is_relative_to(self.root):
            raise WorkspaceError(f"Path is outside the workspace: {relative_path}")
        if is_ignored(candidate.relative_to(self.root).parts):
            raise WorkspaceError(f"Path is not allowed: {relative_path}")
        return candidate

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def read(self, relative_path: str) -> str:
        return self.resolve(relative_path).read_text(encoding="utf-8")

    def write(self, relative_path: str, content: str) -> Path:
        target = self.resolve(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def walk_files(self, start: Path | None = None, skip_binary: bool = True) -> Iterator[str]:
        """Workspace-relative paths of every visible file under start (a folder or a file), sorted.

        Excluded folders are pruned, excluded names and binary files are skipped, and symlinks
        that lead outside the workspace are ignored.
        """
        start = self.root if start is None else start
        if start.is_file():
            candidates = [start]
        else:
            candidates = []
            for dirpath, dirnames, filenames in os.walk(start):
                dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
                candidates += [Path(dirpath) / f for f in sorted(filenames)]
        for path in sorted(candidates, key=lambda p: p.relative_to(self.root).as_posix()):
            real = path.resolve()
            if not real.is_relative_to(self.root) or not real.is_file():
                continue
            if is_ignored(path.relative_to(self.root).parts) or is_ignored(real.relative_to(self.root).parts):
                continue
            if skip_binary and is_binary(real):
                continue
            yield path.relative_to(self.root).as_posix()

    def source_files(self) -> list[str]:
        """List Python source files in the workspace (used to find the current file)."""
        return [rel for rel in self.walk_files(skip_binary=False) if rel.endswith(".py")]
