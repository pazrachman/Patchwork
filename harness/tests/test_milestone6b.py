"""Milestone 6b: grep vs semantic lookup evaluation, model cache, program code only. No network, no model."""

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from patchwork import cli, semantic, tools
from patchwork.lookup_eval import (
    EvalReport, MethodResult, Question, QuestionResult, QuestionsError,
    enclosing_chunk, load_questions, run_lookup_eval,
)
from patchwork.semantic import FastEmbedEmbedder, SemanticIndex, chunk_source
from patchwork.workspace import Workspace

SHOP = '''\
"""Shop with a discount."""
RATE = 1


class Cart:
    discount = 0

    def total(self):
        def apply(x):
            return x - self.discount
        return apply(self.discount)


def price():
    return RATE


def discount_price():
    return price()
'''

REPO_QUESTIONS = Path(__file__).resolve().parents[2] / "lookup_questions.json"


class FakeEmbedder:
    """One fixed vector per chunk name; queries are mapped by their text."""

    model_name = "fake-embedder"

    def __init__(self, documents=None, queries=None):
        self.doc_vectors, self.query_vectors = documents or {}, queries or {}
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append("documents")
        names = [t.split(" ", 1)[0] for t in texts]
        return np.array([self.doc_vectors.get(n, [0, 1]) for n in names], dtype=np.float32)

    def embed_query(self, text):
        self.calls.append(text)
        return np.array(self.query_vectors.get(text, [1, 0]), dtype=np.float32)


@pytest.fixture(autouse=True)
def python_search(monkeypatch):
    monkeypatch.setattr(tools, "_find_rg", lambda: None)  # same search on every machine


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    ws = Workspace(root)
    ws.write("shop.py", SHOP)
    return ws


def question(**changes):
    values = dict(
        id=1, kind="plain English", question="where?", answers=["shop.price"],
        grep_terms=["discount"], semantic_query="find it",
    )
    return Question(**{**values, **changes})


def names(method):
    return [f.name for f in method.found]


# ---------------------------------------------------------------- model cache


@pytest.fixture
def fake_fastembed(monkeypatch):
    """A fastembed whose model only records the cache folder it was started with."""
    seen = []

    class TextEmbedding:
        def __init__(self, model_name):
            seen.append(os.environ.get("FASTEMBED_CACHE_PATH"))

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    return seen


@pytest.mark.parametrize("value", [None, "", "  "])
def test_model_cache_defaults_to_a_permanent_folder(monkeypatch, tmp_path, fake_fastembed, value):
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "restored after the test")
    if value is None:
        monkeypatch.delenv("FASTEMBED_CACHE_PATH")
    else:
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", value)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    FastEmbedEmbedder()._load()
    assert fake_fastembed == [str(tmp_path / ".cache/patchwork/fastembed")]


def test_model_cache_keeps_the_users_choice(monkeypatch, fake_fastembed):
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/my/cache")
    FastEmbedEmbedder()._load()
    assert fake_fastembed == ["/my/cache"]


# ---------------------------------------------------------------- program code only


def test_index_skips_test_files_and_drops_old_ones(ws, monkeypatch):
    for rel in ("tests/helper.py", "test_shop.py", "shop_test.py", "conftest.py", "pkg/tests/x.py"):
        ws.write(rel, "def discount(): pass\n")
    ws.write("contest.py", "x = 1\n")  # similar name, but not a test
    with monkeypatch.context() as m:
        m.setattr(semantic, "is_test_file", lambda rel: False)  # an index from before this rule
        SemanticIndex(ws, FakeEmbedder()).refresh()
    index = SemanticIndex(ws, FakeEmbedder())
    stats = index.refresh()
    assert sorted(index.files) == ["contest.py", "shop.py"]
    assert len(stats.removed) == 5 and stats.chunks_embedded == 0
    assert {c["path"] for c in index.chunks} == {"contest.py", "shop.py"}


def test_grep_side_skips_the_same_files(ws):
    ws.write("a_test.py", "def discount(): pass\n")
    ws.write("notes.txt", "discount\n")
    report = run_lookup_eval(SemanticIndex(ws, FakeEmbedder()), [question()])
    grep, _ = report.questions[0].methods
    assert {f.path for f in grep.found} == {"shop.py"}


# ---------------------------------------------------------------- mapping grep hits


@pytest.mark.parametrize("line, name", [
    (1, "shop"), (2, "shop"), (5, "shop.Cart"), (6, "shop.Cart"), (8, "shop.Cart.total"),
    (10, "shop.Cart.total.apply"), (11, "shop.Cart.total"), (14, "shop.price"), (18, "shop.discount_price"),
])
def test_enclosing_chunk_is_the_innermost(line, name):
    chunks = [vars(c) for c in chunk_source("shop.py", SHOP)]
    assert enclosing_chunk(chunks, "shop.py", line)["name"] == name
    assert enclosing_chunk(chunks, "other.py", line) is None


def test_grep_results_are_the_first_three_distinct_chunks(ws):
    # "discount" is on lines 1, 6, 10, 11 and 18; the answer is only in the fifth chunk.
    report = run_lookup_eval(
        SemanticIndex(ws, FakeEmbedder()), [question(answers=["shop.discount_price"])]
    )
    grep, _ = report.questions[0].methods
    assert names(grep) == ["shop", "shop.Cart", "shop.Cart.total.apply"]
    assert not grep.hit


def test_several_hits_in_one_chunk_count_once_and_terms_keep_their_order(ws):
    q = question(answers=["shop.price"], grep_terms=["self.discount", "def price"])
    report = run_lookup_eval(SemanticIndex(ws, FakeEmbedder()), [q])
    grep, _ = report.questions[0].methods
    assert names(grep) == ["shop.Cart.total.apply", "shop.Cart.total", "shop.price"]
    assert [f.correct for f in grep.found] == [False, False, True]
    assert grep.hit


def test_grep_terms_are_plain_text(ws):
    report = run_lookup_eval(SemanticIndex(ws, FakeEmbedder()), [question(grep_terms=["d.scount"])])
    assert report.questions[0].methods[0].found == []
    assert not report.questions[0].methods[0].hit


# ---------------------------------------------------------------- semantic side and report


def test_semantic_hit_depends_on_the_first_three(ws):
    vectors = {
        "shop.price": [1, 0], "shop.Cart": [1, 0.1], "shop": [1, 0.2], "shop.discount_price": [1, 0.3],
    }
    questions = [
        question(id=1, answers=["shop"]),  # third place
        question(id=2, answers=["shop.discount_price"]),  # fourth place
    ]
    report = run_lookup_eval(SemanticIndex(ws, FakeEmbedder(vectors)), questions)
    first, second = (q.methods[1] for q in report.questions)
    assert names(first) == ["shop.price", "shop.Cart", "shop"]
    assert [f.correct for f in first.found] == [False, False, True]
    assert first.hit and not second.hit
    assert [(r.method, r.hits, r.total) for r in report.summary()] == [("grep", 1, 2), ("semantic", 1, 2)]


def test_indexing_and_warm_up_come_before_the_lookups(ws):
    emb = FakeEmbedder()
    index = SemanticIndex(ws, emb)
    report = run_lookup_eval(index, [question()])
    assert emb.calls == ["documents", "warm up", "find it"]
    assert report.index_time == index.last_refresh.elapsed and report.index_note.startswith("built")

    emb.calls.clear()
    report = run_lookup_eval(index, [question()])
    assert emb.calls == ["warm up", "find it"]
    assert report.index_note.startswith("already up to date")


def test_lookup_times_exclude_indexing_and_warm_up(ws, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("time.perf_counter", lambda: clock[0])

    class Slow(FakeEmbedder):
        def embed_documents(self, texts):
            clock[0] += 100
            return super().embed_documents(texts)

        def embed_query(self, text):
            clock[0] += 50 if text == "warm up" else 0.25
            return super().embed_query(text)

    report = run_lookup_eval(SemanticIndex(ws, Slow()), [question(), question(id=2)])
    assert (report.index_time, report.warmup_time) == (100, 50)
    assert [m.seconds for q in report.questions for m in q.methods] == [0, 0.25, 0, 0.25]
    assert [r.avg_ms for r in report.summary()] == [0, 250]


def test_average_lookup_time_is_in_milliseconds():
    def result(seconds):
        return QuestionResult(question(), [MethodResult("grep", [], seconds), MethodResult("semantic", [], 0.1)], [])

    report = EvalReport(0, "", 0, [result(0.001), result(0.003)])
    assert [r.avg_ms for r in report.summary()] == pytest.approx([2.0, 100.0])


def test_answers_that_match_no_chunk_are_reported(ws):
    report = run_lookup_eval(SemanticIndex(ws, FakeEmbedder()), [question(answers=["shop.prise", "shop.price"])])
    assert report.questions[0].unknown_answers == ["shop.prise"]


# ---------------------------------------------------------------- questions file


def test_the_repo_questions():
    questions = load_questions(REPO_QUESTIONS)
    assert [(q.id, q.kind, q.answers, q.grep_terms, q.semantic_query) for q in questions] == [
        (1, "exact name", ["pricing.compute_cost"], ["def compute_cost"], "compute_cost function"),
        (2, "exact name", ["validators.parse_percentage"], ["parse_percentage"], "parse_percentage"),
        (3, "plain English", ["pricing.compute_cost"], ["discount"], "reduce the total price by a percentage"),
        (4, "plain English", ["cost_calc.build_parser"], ["version"], "show the program version to the user"),
    ]


@pytest.mark.parametrize("change", [
    {"answers": []}, {"answers": "shop.price"}, {"grep_terms": [""]}, {"semantic_query": " "},
    {"kind": "other"}, {"extra": 1},
])
def test_bad_questions_are_rejected(tmp_path, change):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{**vars(question()), **change}]))
    with pytest.raises(QuestionsError):
        load_questions(path)


@pytest.mark.parametrize("text", ["{not json", "[]", "{}", "[1]"])
def test_unreadable_questions_file(tmp_path, text):
    path = tmp_path / "q.json"
    path.write_text(text)
    with pytest.raises(QuestionsError):
        load_questions(path)
    with pytest.raises(QuestionsError):
        load_questions(tmp_path / "missing.json")


# ---------------------------------------------------------------- command


def test_lookup_eval_command(ws, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the CLI writes its log under the current folder
    path = tmp_path / "q.json"
    path.write_text(json.dumps([vars(question())]))
    emb = FakeEmbedder({"shop.price": [1, 0]})
    monkeypatch.setattr(cli, "get_index", lambda w: SemanticIndex(w, emb))
    result = CliRunner().invoke(cli.app, ["lookup-eval", str(path), "-w", str(ws.root)])
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.startswith("Indexing: ") and "built: 1 files added" in out
    assert "grep terms: 'discount'" in out and "semantic query: 'find it'" in out
    assert "✓ 1. shop.price  shop.py:14-15" in out
    assert out.count("✓") == 1
    grep_row, semantic_row = out.strip().splitlines()[-2:]
    assert grep_row.split()[:2] == ["grep", "0/1"] and semantic_row.split()[:2] == ["semantic", "1/1"]


def test_lookup_eval_command_bad_file(ws, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli.app, ["lookup-eval", "missing.json", "-w", str(ws.root)])
    assert result.exit_code == 1 and "Could not read" in result.output
