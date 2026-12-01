"""Semantic code search: find Python code by meaning, with a local embedding model.

Each Python program file the workspace shows (Workspace.walk_files, so the usual exclusions apply;
test files are skipped, by the same rule that protects them from edits) is split with the ast module into one chunk per function, method and class, plus one chunk for the
module-level code that is outside all of them. Chunks are embedded with fastembed
(BAAI/bge-small-en-v1.5, downloaded once to ~/.cache/patchwork/fastembed unless FASTEMBED_CACHE_PATH is set) and
stored under <workspace>/.patchwork/index/ together with the sha256 of every file. refresh()
re-embeds only files that were added or changed and drops deleted ones, so searching after a
small edit is fast. The index folder is itself excluded from the workspace, so the model never
sees it and it is never copied into the test sandbox.

The embedder is injectable: anything with embed_documents(texts) and embed_query(text) works,
which is how the tests run without the model.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol, Sequence

import numpy as np

from .workspace import Workspace, is_test_file

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
CACHE_ENV = "FASTEMBED_CACHE_PATH"
# bge models are trained to match a query written like this against plain passages.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_DIR = PurePosixPath(".patchwork/index")
META_FILE = "meta.json"
VECTORS_FILE = "vectors.npy"
INDEX_VERSION = 1
MAX_CHUNK_CHARS = 4000  # the model reads ~512 tokens; longer text only costs time
MAX_FILE_BYTES = 1_000_000  # skip huge generated files


# ---------------------------------------------------------------- chunking


@dataclass(frozen=True)
class Chunk:
    path: str  # workspace-relative, e.g. "pkg/pricing.py"
    name: str  # dotted, e.g. "pkg.pricing.Invoice.total"
    start: int  # first line, 1-based
    end: int  # last line, inclusive
    text: str


def module_name(path: str) -> str:
    """'pkg/pricing.py' -> 'pkg.pricing'; 'pkg/__init__.py' -> 'pkg'."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if len(parts) > 1 and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def chunk_source(path: str, source: str) -> list[Chunk]:
    """Split one Python file into chunks: every function, method and class (nested ones too),
    plus one chunk holding the module-level lines outside every top-level def and class.

    A def's range starts at its first decorator. A file that does not parse becomes a single
    module chunk, so it can still be found.
    """
    lines = source.splitlines()
    module = module_name(path)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        log.debug("Could not parse %s; indexing it as one chunk", path)
        return [Chunk(path, module, 1, len(lines), source)] if source.strip() else []

    chunks: list[Chunk] = []
    covered: set[int] = set()  # lines inside top-level defs and classes

    def visit(body: list[ast.stmt], prefix: str, top_level: bool) -> None:
        for node in body:
            if not isinstance(node, _DEFS):
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = node.end_lineno or node.lineno
            name = f"{prefix}.{node.name}"
            chunks.append(Chunk(path, name, start, end, "\n".join(lines[start - 1 : end])))
            if top_level:
                covered.update(range(start, end + 1))
            visit(node.body, name, False)

    visit(tree.body, module, True)

    rest = [n for n in range(1, len(lines) + 1) if n not in covered and lines[n - 1].strip()]
    if rest:
        text = "\n".join(lines[n - 1] for n in rest)
        chunks.append(Chunk(path, module, rest[0], rest[-1], text))
    chunks.sort(key=lambda c: (c.start, -c.end))
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """What the model reads for a chunk: its name and location, then its code."""
    return f"{chunk.name} ({chunk.path})\n{chunk.text}"[:MAX_CHUNK_CHARS]


# ---------------------------------------------------------------- embedders


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def use_permanent_cache() -> None:
    """Keep the model in ~/.cache, not fastembed's default temp folder, unless the user chose a place."""
    if not os.environ.get(CACHE_ENV, "").strip():
        os.environ[CACHE_ENV] = str(Path.home() / ".cache" / "patchwork" / "fastembed")


class FastEmbedEmbedder:
    """fastembed's TextEmbedding. The model loads on first use (downloading it the first time)."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            use_permanent_cache()
            from fastembed import TextEmbedding  # imported here: loading onnxruntime is slow

            start = time.perf_counter()
            self._model = TextEmbedding(model_name=self.model_name)
            log.info("Loaded embedding model %s in %.1fs", self.model_name, time.perf_counter() - start)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return np.asarray(list(self._load().embed(list(texts))), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return np.asarray(next(iter(self._load().embed([prefix + text]))), dtype=np.float32)


# ---------------------------------------------------------------- index


@dataclass(frozen=True)
class SearchResult:
    path: str
    start: int
    end: int
    name: str
    score: float

    def line(self) -> str:
        return f"{self.path}:{self.start}-{self.end} {self.name} ({self.score:.2f})"


@dataclass
class RefreshStats:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_embedded: int = 0
    total_chunks: int = 0
    elapsed: float = 0.0
    rebuilt: bool = False  # no usable index existed (or the model changed)

    @property
    def updated(self) -> bool:
        return bool(self.added or self.changed or self.removed or self.rebuilt)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SemanticIndex:
    """Embeddings of a workspace's Python chunks, kept in sync with the files on disk."""

    def __init__(self, ws: Workspace, embedder: Embedder | None = None):
        self.ws = ws
        self.embedder = embedder or FastEmbedEmbedder()
        self.dir = ws.root / INDEX_DIR
        self.files: dict[str, str] = {}  # path -> sha256 of the indexed content
        self.chunks: list[dict] = []  # {"path", "name", "start", "end"}, one per vector row
        self.vectors = np.zeros((0, 0), dtype=np.float32)  # normalized, one row per chunk
        self.last_refresh: RefreshStats | None = None
        self._loaded = False

    # -- storage

    def _load(self) -> bool:
        """Read the saved index. False when there is none or it can't be used."""
        meta_path, vec_path = self.dir / META_FILE, self.dir / VECTORS_FILE
        if not meta_path.is_file() or not vec_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vectors = np.load(vec_path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            log.warning("Ignoring unreadable semantic index in %s: %s", self.dir, exc)
            return False
        if meta.get("version") != INDEX_VERSION or meta.get("model") != self.embedder.model_name:
            log.info("Semantic index was built with another model or format; rebuilding")
            return False
        if len(meta.get("chunks", [])) != len(vectors):
            log.warning("Semantic index in %s is inconsistent; rebuilding", self.dir)
            return False
        self.files, self.chunks, self.vectors = dict(meta["files"]), list(meta["chunks"]), vectors
        return True

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": INDEX_VERSION,
            "model": self.embedder.model_name,
            "files": self.files,
            "chunks": self.chunks,
        }
        # Write both files to temporaries first, so a crash never leaves half an index.
        with tempfile.NamedTemporaryFile(dir=self.dir, suffix=".npy", delete=False) as handle:
            np.save(handle, self.vectors, allow_pickle=False)
            vec_tmp = handle.name
        with tempfile.NamedTemporaryFile("w", dir=self.dir, suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(meta, handle)
            meta_tmp = handle.name
        os.replace(vec_tmp, self.dir / VECTORS_FILE)
        os.replace(meta_tmp, self.dir / META_FILE)

    # -- refresh

    def _current_files(self) -> dict[str, bytes]:
        found = {}
        for rel in self.ws.walk_files():
            if not rel.endswith(".py") or is_test_file(rel):
                continue
            path = self.ws.root / rel
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    log.debug("Skipping %s for the semantic index: too large", rel)
                    continue
                found[rel] = path.read_bytes()
            except OSError as exc:
                log.debug("Skipping %s for the semantic index: %s", rel, exc)
        return found

    def refresh(self) -> RefreshStats:
        """Bring the index up to date: embed added and changed files, drop deleted ones."""
        start = time.perf_counter()
        stats = RefreshStats()
        if not self._loaded:
            stats.rebuilt = not self._load()
            self._loaded = True

        current = self._current_files()
        hashes = {rel: _sha256(data) for rel, data in current.items()}
        stats.added = sorted(rel for rel in hashes if rel not in self.files)
        stats.changed = sorted(rel for rel in hashes if rel in self.files and self.files[rel] != hashes[rel])
        stats.removed = sorted(rel for rel in self.files if rel not in hashes)
        stale = set(stats.changed) | set(stats.removed)

        if stats.updated:
            keep = [i for i, c in enumerate(self.chunks) if c["path"] not in stale]
            chunks = [self.chunks[i] for i in keep]
            vectors = [self.vectors[keep]] if keep else []

            new_chunks: list[Chunk] = []
            for rel in stats.added + stats.changed:
                new_chunks += chunk_source(rel, current[rel].decode("utf-8", errors="replace"))
            if new_chunks:
                embedded = _normalize(self.embedder.embed_documents([embedding_text(c) for c in new_chunks]))
                vectors.append(embedded)
                chunks += [{"path": c.path, "name": c.name, "start": c.start, "end": c.end} for c in new_chunks]
            self.chunks = chunks
            self.vectors = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), dtype=np.float32)
            self.files = hashes
            stats.chunks_embedded = len(new_chunks)
            self._save()

        stats.total_chunks = len(self.chunks)
        stats.elapsed = time.perf_counter() - start
        self.last_refresh = stats
        if stats.updated:
            log.info(
                "Semantic index updated in %.2fs: %d added %s, %d changed %s, %d removed %s; "
                "%d chunks embedded, %d in total%s",
                stats.elapsed, len(stats.added), stats.added, len(stats.changed), stats.changed,
                len(stats.removed), stats.removed, stats.chunks_embedded, stats.total_chunks,
                " (new index)" if stats.rebuilt else "",
            )
        else:
            log.debug("Semantic index up to date (%d chunks)", stats.total_chunks)
        return stats

    # -- search

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        """Refresh the index, then return the k chunks most similar to the query (cosine)."""
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        self.refresh()
        return self.lookup(query, k)

    def lookup(self, query: str, k: int = 5) -> list[SearchResult]:
        """Rank the chunks of the index as it is now, without refreshing it first."""
        if not self.chunks:
            return []
        q = _normalize(self.embedder.embed_query(query.strip()))[0]
        scores = self.vectors @ q
        top = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchResult(
                path=self.chunks[i]["path"], start=self.chunks[i]["start"], end=self.chunks[i]["end"],
                name=self.chunks[i]["name"], score=float(scores[i]),
            )
            for i in top
        ]


# One index per workspace folder, so the embedding model loads once per process.
_indexes: dict[Path, SemanticIndex] = {}


def get_index(ws: Workspace) -> SemanticIndex:
    if ws.root not in _indexes:
        _indexes[ws.root] = SemanticIndex(ws)
    return _indexes[ws.root]
