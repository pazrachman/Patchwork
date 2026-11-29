"""Milestone 6a: semantic search. No network and no model: a small fake embedder stands in for fastembed."""

import json
import textwrap

import numpy as np
import pytest

from patchwork import semantic
from patchwork.semantic import SemanticIndex, chunk_source, module_name
from patchwork.tools import TOOL_SCHEMAS, execute_tool
from patchwork.workspace import Workspace

PRICING = textwrap.dedent('''\
    """Prices."""
    import math

    RATE = 0.2


    def compute_cost(items):
        total = sum(items)
        return total * (1 + RATE)


    class Invoice:
        """An invoice."""

        def __init__(self, items):
            self.items = items

        @property
        def total(self):
            def helper(x):
                return x
            return helper(compute_cost(self.items))


    if __name__ == "__main__":
        print(compute_cost([1, 2]))
''')


class FakeEmbedder:
    """Bag of words over a tiny vocabulary: a text points toward the words it contains."""

    model_name = "fake-embedder"
    VOCAB = ("cost", "invoice", "discount", "shipping", "tax", "total", "print")

    def __init__(self):
        self.documents: list[str] = []  # every text embedded as a document, in order

    def _vector(self, text: str) -> np.ndarray:
        lower = text.lower()
        return np.array([lower.count(w) for w in self.VOCAB] + [0.01], dtype=np.float32)

    def embed_documents(self, texts):
        self.documents += list(texts)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return Workspace(root)


def by_name(chunks):
    return {c.name: (c.start, c.end) for c in chunks}


# ---------------------------------------------------------------- chunking


def test_module_name():
    assert module_name("pricing.py") == "pricing"
    assert module_name("pkg/sub/pricing.py") == "pkg.sub.pricing"
    assert module_name("pkg/__init__.py") == "pkg"


def test_chunks_functions_methods_classes_and_module_code():
    chunks = chunk_source("pricing.py", PRICING)
    assert by_name(chunks) == {
        "pricing.compute_cost": (7, 9),
        "pricing.Invoice": (12, 22),
        "pricing.Invoice.__init__": (15, 16),
        "pricing.Invoice.total": (18, 22),  # starts at its decorator
        "pricing.Invoice.total.helper": (20, 21),
        "pricing": (1, 26),  # module-level code: docstring, import, RATE, __main__ block
    }
    lines = PRICING.splitlines()
    for c in chunks:
        if c.name != "pricing":
            assert c.text == "\n".join(lines[c.start - 1 : c.end])
    module = next(c for c in chunks if c.name == "pricing")
    assert "RATE = 0.2" in module.text and "print(compute_cost" in module.text
    assert "def compute_cost" not in module.text and "class Invoice" not in module.text


def test_chunk_async_function_and_package_path():
    chunks = chunk_source("pkg/__init__.py", "async def fetch():\n    return 1\n")
    assert by_name(chunks) == {"pkg.fetch": (1, 2)}  # no module-level code left, so no module chunk


def test_unparsable_file_is_one_chunk():
    chunks = chunk_source("broken.py", "def oops(:\n    pass\n")
    assert [(c.name, c.start, c.end) for c in chunks] == [("broken", 1, 2)]
    assert chunk_source("empty.py", "") == []


# ---------------------------------------------------------------- incremental refresh


def test_refresh_adds_edits_and_deletes_incrementally(ws):
    emb = FakeEmbedder()
    ws.write("pricing.py", PRICING)
    ws.write("ship.py", "def shipping_cost(w):\n    return w * 2\n")
    ws.write("notes.txt", "def not_python(): pass\n")  # only .py files are indexed
    (ws.root / ".env").write_text("def secret(): pass\n")  # excluded like everywhere else
    (ws.root / ".venv").mkdir()
    (ws.root / ".venv/lib.py").write_text("def hidden(): pass\n")

    index = SemanticIndex(ws, emb)
    stats = index.refresh()
    assert stats.rebuilt and stats.added == ["pricing.py", "ship.py"]
    assert stats.chunks_embedded == 7
    assert (ws.root / ".patchwork/index/meta.json").is_file()
    meta = json.loads((ws.root / ".patchwork/index/meta.json").read_text())
    assert set(meta["files"]) == {"pricing.py", "ship.py"}
    assert len(meta["files"]["ship.py"]) == 64  # sha256 hex

    # Nothing changed: nothing embedded, even from a fresh process (index loaded from disk).
    emb2 = FakeEmbedder()
    index2 = SemanticIndex(ws, emb2)
    stats = index2.refresh()
    assert not stats.updated and emb2.documents == [] and stats.total_chunks == 7

    # Add a file, edit one, delete one: only the added and edited files are embedded.
    ws.write("tax.py", "def tax(x):\n    return x * 0.2\n")
    ws.write("ship.py", "def shipping_cost(w):\n    return w * 3\n\n\ndef free_shipping():\n    return 0\n")
    (ws.root / "pricing.py").unlink()
    stats = index2.refresh()
    assert (stats.added, stats.changed, stats.removed) == (["tax.py"], ["ship.py"], ["pricing.py"])
    assert stats.chunks_embedded == 3
    assert len(emb2.documents) == 3 and not any("pricing" in d for d in emb2.documents)
    names = sorted(c["name"] for c in index2.chunks)
    assert names == ["ship.free_shipping", "ship.shipping_cost", "tax.tax"]
    assert index2.vectors.shape[0] == 3

    # The saved index matches what is in memory.
    index3 = SemanticIndex(ws, FakeEmbedder())
    assert not index3.refresh().updated
    assert sorted(c["name"] for c in index3.chunks) == names


def test_changing_the_model_rebuilds_the_index(ws):
    ws.write("tax.py", "def tax(x):\n    return x\n")
    SemanticIndex(ws, FakeEmbedder()).refresh()
    other = FakeEmbedder()
    other.model_name = "another-model"
    stats = SemanticIndex(ws, other).refresh()
    assert stats.rebuilt and stats.chunks_embedded == 1


def test_corrupt_index_is_rebuilt(ws):
    ws.write("tax.py", "def tax(x):\n    return x\n")
    SemanticIndex(ws, FakeEmbedder()).refresh()
    (ws.root / ".patchwork/index/meta.json").write_text("{not json")
    stats = SemanticIndex(ws, FakeEmbedder()).refresh()
    assert stats.rebuilt and stats.total_chunks == 1


def test_index_folder_is_invisible_to_the_model(ws):
    ws.write("tax.py", "def tax(x):\n    return x\n")
    SemanticIndex(ws, FakeEmbedder()).refresh()
    assert list(ws.walk_files()) == ["tax.py"]


# ---------------------------------------------------------------- search


class FixedEmbedder:
    """Fixed vectors: each chunk gets the vector of the first key that occurs in its name."""

    model_name = "fixed-embedder"

    def __init__(self, documents: dict[str, list[float]], queries: dict[str, list[float]]):
        self.doc_vectors, self.query_vectors = documents, queries

    def embed_documents(self, texts):
        names = [t.split(" ", 1)[0] for t in texts]  # embedding text starts with the chunk name
        return np.array([next(v for k, v in self.doc_vectors.items() if k in n) for n in names], dtype=np.float32)

    def embed_query(self, text):
        return np.array(self.query_vectors[text], dtype=np.float32)


def test_search_ranks_by_cosine_similarity(ws):
    ws.write("billing.py", "def a():\n    pass\n\n\ndef b():\n    pass\n\n\ndef c():\n    pass\n")
    emb = FixedEmbedder(
        # Lengths differ on purpose: only the direction may count (cosine, not dot product).
        documents={"billing.a": [10, 0, 0], "billing.b": [0.8, 0.6, 0], "billing.c": [0, 0, 1]},
        queries={"first": [1, 0, 0], "third": [0, 0, 5], "between": [1, 1, 0]},
    )
    index = SemanticIndex(ws, emb)

    results = index.search("first", k=2)
    assert [(r.name, r.path, r.start, r.end) for r in results] == [
        ("billing.a", "billing.py", 1, 2),
        ("billing.b", "billing.py", 5, 6),
    ]
    assert [r.score for r in results] == pytest.approx([1.0, 0.8])
    assert results[0].line() == "billing.py:1-2 billing.a (1.00)"

    assert [r.name for r in index.search("third", k=1)] == ["billing.c"]
    between = index.search("between", k=5)  # k larger than the index returns everything
    assert [r.name for r in between] == ["billing.b", "billing.a", "billing.c"]
    assert [r.score for r in between] == pytest.approx([0.9899, 0.7071, 0.0], abs=1e-3)


def test_search_refreshes_first(ws):
    index = SemanticIndex(ws, FakeEmbedder())
    assert index.search("tax") == []
    ws.write("tax.py", "def tax(x):\n    return x * 0.2\n")
    assert [r.name for r in index.search("tax")] == ["tax.tax"]
    assert index.last_refresh.added == ["tax.py"]


def test_search_rejects_empty_query(ws):
    with pytest.raises(ValueError):
        SemanticIndex(ws, FakeEmbedder()).search("  ")


# ---------------------------------------------------------------- tool


def test_semantic_search_tool(ws, monkeypatch):
    ws.write("billing.py", "def apply_discount(price, discount):\n    return price - discount\n")
    monkeypatch.setattr(semantic, "get_index", lambda w: SemanticIndex(w, FakeEmbedder()))
    out = execute_tool(ws, "semantic_search", json.dumps({"query": "discount"}), lambda d: True)
    first = out.splitlines()[0]
    assert first.startswith("billing.py:1-2 billing.apply_discount (")
    assert first.endswith(")")

    missing = execute_tool(ws, "semantic_search", "{}", lambda d: True)
    assert missing.startswith("Error: invalid arguments")


def test_semantic_search_tool_reports_unavailable_model(ws, monkeypatch):
    class Broken:
        def search(self, query, k):
            raise RuntimeError("model download failed")

    monkeypatch.setattr(semantic, "get_index", lambda w: Broken())
    out = execute_tool(ws, "semantic_search", json.dumps({"query": "x"}), lambda d: True)
    assert out.startswith("Error: semantic search is unavailable (model download failed)")


def test_semantic_search_schema():
    schema = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}["semantic_search"]
    assert schema["required"] == ["query"]
