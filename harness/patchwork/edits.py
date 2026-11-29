"""Ask the model for an edit (whole file or diff), validate it, preview it and apply it safely."""

import difflib
import hashlib
import logging
import time
from dataclasses import dataclass, field

from . import diff_edit, patching, whole_file
from .llm import ChatResult, ModelError, chat
from .patching import PatchError
from .whole_file import ReplyFormatError
from .workspace import Workspace, WorkspaceError

log = logging.getLogger(__name__)

EDIT_MODES = ("diff", "whole")


class StaleFileError(Exception):
    """Raised when the file changed after the model read it."""


def file_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Usage:
    """Totals across every model call made for one edit (including retries)."""

    calls: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    cost: float | None = 0.0
    elapsed: float = 0.0
    reasoning_tokens: int | None = 0

    def add(self, result: ChatResult) -> None:
        self.calls += 1
        self.input_tokens = _add(self.input_tokens, result.prompt_tokens)
        self.output_tokens = _add(self.output_tokens, result.completion_tokens)
        self.cost = _add(self.cost, result.cost)
        self.reasoning_tokens = _add(self.reasoning_tokens, result.reasoning_tokens)


def _add(total, value):
    # Once any call is missing a measurement, the total becomes unavailable.
    return None if total is None or value is None else total + value


@dataclass
class Proposal:
    mode: str
    path: str
    base_hash: str  # hash of the file version the model read
    original: str
    patch: str | None = None  # diff mode
    new_content: str | None = None  # whole-file mode
    usage: Usage = field(default_factory=Usage)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def preview(self) -> str:
        """A unified diff for the user to review, in either mode."""
        if self.patch is not None:
            return self.patch
        if self.new_content is None:
            return ""
        return "".join(
            difflib.unified_diff(
                self.original.splitlines(keepends=True),
                self.new_content.splitlines(keepends=True),
                fromfile=f"a/{self.path}",
                tofile=f"b/{self.path}",
            )
        )


def propose_edit(
    ws: Workspace, model: str, request: str, path: str, mode: str, max_attempts: int = 2, chat_fn=chat
) -> Proposal:
    """Ask the model for an edit. Retries with the error message when the reply is unusable."""
    if mode not in EDIT_MODES:
        raise ValueError(f"Unknown edit mode: {mode}")

    original = ws.read(path)
    proposal = Proposal(mode=mode, path=path, base_hash=file_hash(original), original=original)
    if mode == "diff":
        messages = diff_edit.build_messages(request, path, original)
    else:
        messages = whole_file.build_messages(request, path, original)

    start = time.perf_counter()
    for attempt in range(1, max_attempts + 1):
        try:
            result = chat_fn(messages, model)
        except ModelError as exc:
            proposal.error = str(exc)
            log.exception("Model call failed (%s mode, attempt %d)", mode, attempt)
            break
        proposal.usage.add(result)

        try:
            if mode == "diff":
                patch = patching.extract_diff(result.content)
                patching.check_patch(ws, patch)
                proposal.patch = patch
            else:
                _, content = whole_file.parse_reply(result.content)
                proposal.new_content = content
            proposal.error = None
            log.info("%s edit accepted on attempt %d", mode, attempt)
            break
        except (PatchError, ReplyFormatError, WorkspaceError) as exc:
            proposal.error = str(exc)
            log.warning("%s edit rejected on attempt %d: %s", mode, attempt, exc)
            log.debug("Rejected reply:\n%s", result.content)
            messages = messages + [
                {"role": "assistant", "content": result.content},
                {
                    "role": "user",
                    "content": f"That reply could not be used: {exc}\n"
                    "Try again against the same original file, following the format exactly.",
                },
            ]

    proposal.usage.elapsed = time.perf_counter() - start
    return proposal


def apply_proposal(ws: Workspace, proposal: Proposal) -> str:
    """Apply a validated proposal. Raises and leaves files unchanged if anything is wrong.

    Returns how it was applied: "git apply", "content match" or "whole file".
    """
    if not proposal.ok:
        raise PatchError(f"Nothing to apply: {proposal.error}")
    current = ws.read(proposal.path)
    if file_hash(current) != proposal.base_hash:
        raise StaleFileError(f"{proposal.path} changed after the model read it")
    if proposal.patch is not None:
        method = patching.apply_patch(ws, proposal.patch)
    else:
        ws.write(proposal.path, proposal.new_content)
        method = "whole file"
    log.info("Applied %s edit to %s (%s)", proposal.mode, proposal.path, method)
    return method
