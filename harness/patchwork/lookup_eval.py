"""Grep vs semantic search: which finds the marked answer among its first 3 functions or blocks?

Both methods see exactly the same files (the indexed program files, so no tests) and the same ast
chunks: a grep hit counts as the innermost chunk that encloses its line. Grep hits keep file and
line order, as the search tool returns them.

Lookup times cover only the search itself. Before anything is timed, the index is refreshed
(reported separately), the model is warmed up and the file list is made. Mapping grep hits to
chunks is scoring work, so it is not timed either.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from .semantic import SemanticIndex, module_name
from .tools import find_hits

log = logging.getLogger(__name__)

TOP = 3  # a question is a hit when a marked answer is among this many distinct chunks
GREP, SEMANTIC = "grep", "semantic"
KINDS = ("exact name", "plain English")


class QuestionsError(Exception):
    """The questions file is missing or malformed."""


@dataclass(frozen=True)
class Question:
    id: int | str
    kind: str
    question: str
    answers: list[str]  # chunk names, marked in advance
    grep_terms: list[str]
    semantic_query: str


@dataclass(frozen=True)
class Found:
    name: str
    path: str
    start: int
    end: int
    correct: bool


@dataclass
class MethodResult:
    method: str
    found: list[Found]
    seconds: float

    @property
    def hit(self) -> bool:
        return any(f.correct for f in self.found)


@dataclass
class QuestionResult:
    question: Question
    methods: list[MethodResult]
    unknown_answers: list[str]  # marked answers that match no chunk (a typo, or renamed code)


@dataclass(frozen=True)
class SummaryRow:
    method: str
    hits: int
    total: int
    avg_ms: float


@dataclass
class EvalReport:
    index_time: float
    index_note: str
    warmup_time: float
    questions: list[QuestionResult]

    def summary(self) -> list[SummaryRow]:
        rows = []
        for method in (GREP, SEMANTIC):
            results = [m for q in self.questions for m in q.methods if m.method == method]
            avg = sum(m.seconds for m in results) / len(results) * 1000
            rows.append(SummaryRow(method, sum(m.hit for m in results), len(results), avg))
        return rows


def load_questions(path: Path) -> list[Question]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QuestionsError(f"Could not read {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise QuestionsError(f"{path} must contain a non-empty list of questions")

    def is_text(value) -> bool:
        return isinstance(value, str) and bool(value.strip())

    questions = []
    for n, item in enumerate(data, start=1):
        if not isinstance(item, dict) or set(item) != set(Question.__dataclass_fields__):
            raise QuestionsError(f"Question {n} must have exactly: {', '.join(Question.__dataclass_fields__)}")
        for key in ("question", "semantic_query"):
            if not is_text(item[key]):
                raise QuestionsError(f"Question {n}: '{key}' must be a non-empty string")
        for key in ("answers", "grep_terms"):
            if not isinstance(item[key], list) or not item[key] or not all(is_text(v) for v in item[key]):
                raise QuestionsError(f"Question {n}: '{key}' must be a non-empty list of strings")
        if item["kind"] not in KINDS:
            raise QuestionsError(f"Question {n}: 'kind' must be one of {', '.join(KINDS)}")
        questions.append(Question(**item))
    return questions


def enclosing_chunk(chunks: list[dict], path: str, line: int) -> dict | None:
    """The innermost function, method or class around a line, else the file's module-level chunk."""
    module = None
    best = None
    for chunk in chunks:
        if chunk["path"] != path:
            continue
        if chunk["name"] == module_name(path):
            module = chunk  # its range spans the defs too, so it is only the fallback
        elif chunk["start"] <= line <= chunk["end"]:
            if best is None or chunk["end"] - chunk["start"] < best["end"] - best["start"]:
                best = chunk
    return best or module


def _first_distinct(chunks: list[dict], answers: list[str]) -> list[Found]:
    found: list[Found] = []
    seen = set()
    for c in chunks:
        key = (c["path"], c["name"], c["start"], c["end"])
        if key not in seen:
            seen.add(key)
            found.append(Found(c["name"], c["path"], c["start"], c["end"], c["name"] in answers))
        if len(found) == TOP:
            break
    return found


def _grep(index: SemanticIndex, files: list[str], q: Question) -> MethodResult:
    start = time.perf_counter()
    hits = [hit for term in q.grep_terms for hit in find_hits(index.ws, files, term)]
    seconds = time.perf_counter() - start
    enclosing = [enclosing_chunk(index.chunks, rel, line) for rel, line, _ in hits]
    return MethodResult(GREP, _first_distinct([c for c in enclosing if c], q.answers), seconds)


def _semantic(index: SemanticIndex, q: Question) -> MethodResult:
    start = time.perf_counter()
    results = index.lookup(q.semantic_query, k=TOP)  # one result per chunk, so already distinct
    seconds = time.perf_counter() - start
    chunks = [{"path": r.path, "name": r.name, "start": r.start, "end": r.end} for r in results]
    return MethodResult(SEMANTIC, _first_distinct(chunks, q.answers), seconds)


def run_lookup_eval(index: SemanticIndex, questions: list[Question]) -> EvalReport:
    stats = index.refresh()
    if stats.updated:
        note = (
            f"{'built' if stats.rebuilt else 'updated'}: {len(stats.added)} files added, "
            f"{len(stats.changed)} changed, {len(stats.removed)} removed, {stats.chunks_embedded} chunks embedded"
        )
    else:
        note = f"already up to date, {stats.total_chunks} chunks"

    start = time.perf_counter()
    index.embedder.embed_query("warm up")  # loads the model, which refresh() may not have needed
    warmup = time.perf_counter() - start

    files = sorted(index.files)
    names = {c["name"] for c in index.chunks}
    results = []
    for q in questions:
        unknown = [a for a in q.answers if a not in names]
        if unknown:
            log.warning("Question %s: marked answers match no chunk: %s", q.id, ", ".join(unknown))
        results.append(QuestionResult(q, [_grep(index, files, q), _semantic(index, q)], unknown))
    report = EvalReport(stats.elapsed, note, warmup, results)
    for row in report.summary():
        log.info("Lookup eval %s: %d/%d hits, %.2f ms on average", row.method, row.hits, row.total, row.avg_ms)
    return report
