"""The workspace is the only folder the model is allowed to read or change."""

from pathlib import Path

# Folders and files the model must never see or touch.
IGNORED_NAMES = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".patchwork", ".env"}


class WorkspaceError(Exception):
    """Raised when a path points outside the workspace or at a forbidden file."""


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"Workspace folder does not exist: {self.root}")

    def resolve(self, relative_path: str) -> Path:
        """Turn a path from the model into a safe absolute path inside the workspace."""
        if not relative_path or not relative_path.strip():
            raise WorkspaceError("Empty file path")
        candidate = (self.root / relative_path.strip()).resolve()
        if candidate == self.root or not candidate.is_relative_to(self.root):
            raise WorkspaceError(f"Path is outside the workspace: {relative_path}")
        if any(part in IGNORED_NAMES for part in candidate.relative_to(self.root).parts):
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

    def source_files(self) -> list[str]:
        """List Python source files in the workspace (used to find the current file)."""
        files = []
        for path in sorted(self.root.rglob("*.py")):
            rel_parts = path.relative_to(self.root).parts
            if not any(part in IGNORED_NAMES for part in rel_parts):
                files.append(path.relative_to(self.root).as_posix())
        return files
