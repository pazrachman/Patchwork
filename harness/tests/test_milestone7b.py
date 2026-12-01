"""Milestone 7b: model check, /model, and compare-models. Fake chat, model list and test runner:
no network and no Docker. git runs for real, on small repositories in tmp_path."""

import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from patchwork import cli, models, sandbox
from patchwork.llm import ModelError
from patchwork.model_runs import (
    SetupError, folder_names, format_table, results_markdown, row_cells, run_models, safe_name,
)
from patchwork.models import MISSING, NO_TOOLS, OK, UNKNOWN, ModelListError, check_model
from patchwork.sandbox import SandboxError, TestFailure, TestRun
from test_milestone3 import FakeChat, GOOD_DIFF, ORIGINAL, reply, run_cli, tool_call, ws  # noqa: F401

# ---------------------------------------------------------------- check_model


def test_check_model_ok_missing_and_no_tools():
    assert check_model("fake/model").status == OK
    assert check_model("  fake/model ").model_id == "fake/model"
    missing = check_model("fake/modle")
    assert missing.status == MISSING and missing.rejected
    assert "fake/modle does not exist" in missing.reason and "Similar IDs: fake/model" in missing.reason
    no_tools = check_model("fake/no-tools")
    assert no_tools.status == NO_TOOLS and no_tools.rejected and "does not support tools" in no_tools.reason
    assert check_model("fake/no-tools", need_tools=False).status == OK
    assert check_model(" ").status == MISSING


def test_check_model_accepts_dated_names_and_routing_suffixes():
    assert check_model("fake/model-20260101").status == OK
    assert check_model("fake/model:nitro").status == OK
    assert check_model("fake/no-tools:nitro").status == NO_TOOLS
    assert check_model("fake/model:free").status == MISSING  # free variants are listed separately


def test_check_model_without_parameter_list_has_no_tools():
    assert check_model("x", fetch=lambda: [{"id": "x"}]).status == NO_TOOLS
    assert check_model("x", fetch=lambda: [{"id": "x", "supported_parameters": None}]).status == NO_TOOLS


def test_unreadable_model_list_is_unknown_not_rejected():
    def fail():
        raise ModelListError("network down")

    check = check_model("fake/model", fetch=fail)
    assert check.status == UNKNOWN and not check.rejected and "network down" in check.reason


@pytest.fixture
def real_fetch(monkeypatch):
    """models.fetch_models itself (conftest replaces it), on top of a fake httpx.get."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("patchwork.models_unpatched", models.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def use(get):
        monkeypatch.setattr(httpx, "get", get)
        return module

    return use


def test_fetch_models_sends_no_key(real_fetch, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    seen = []

    def get(url, **kwargs):
        seen.append((url, kwargs))
        return httpx.Response(200, json={"data": [{"id": "a/b"}, "junk"]}, request=httpx.Request("GET", url))

    assert real_fetch(get).fetch_models() == [{"id": "a/b"}]
    assert seen[0][0] == "https://openrouter.ai/api/v1/models" and "secret" not in str(seen)
    assert "headers" not in seen[0][1]


@pytest.mark.parametrize("status, body", [(500, "{}"), (200, "not json"), (200, "{}"), (200, '{"data": 3}'), (200, "[]")])
def test_fetch_models_reports_bad_answers(real_fetch, status, body):
    module = real_fetch(lambda url, **k: httpx.Response(status, text=body, request=httpx.Request("GET", url)))
    with pytest.raises(module.ModelListError):
        module.fetch_models()


def test_fetch_models_reports_network_errors(real_fetch):
    def get(url, **kwargs):
        raise httpx.ConnectError("offline")

    with pytest.raises(Exception, match="offline"):
        real_fetch(get).fetch_models()


# ---------------------------------------------------------------- patchwork run


@pytest.fixture
def session(tmp_path, monkeypatch, ws):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    return ws


class ModelRecorder(FakeChat):
    """FakeChat that also records which model was asked."""

    def __init__(self, *replies):
        super().__init__(*replies)
        self.models = []

    def __call__(self, messages, model, tools=None):
        self.models.append(model)
        return super().__call__(messages, model, tools)


def test_run_asks_for_another_model_until_one_works(session, monkeypatch):
    fake = ModelRecorder(reply("ok"))
    out = run_cli(monkeypatch, fake, session, "fake/no-tools\nfake/other\nhello\nexit\n", "-m", "fake/nothing")
    assert "fake/nothing does not exist" in out and "fake/no-tools does not support tools" in out
    assert "model: fake/other" in out and "patchwork [fake/other]> " in out
    assert fake.models == ["fake/other"]


def test_run_allows_a_model_without_tools_in_diff_mode(session, monkeypatch):
    out = run_cli(monkeypatch, FakeChat(), session, "exit\n", "-m", "fake/no-tools", "-e", "diff")
    assert "model: fake/no-tools" in out and "does not support tools" not in out


def test_run_continues_with_a_warning_when_the_list_is_unreadable(session, monkeypatch):
    def fail():
        raise ModelListError("offline")

    monkeypatch.setattr(models, "fetch_models", fail)
    out = run_cli(monkeypatch, FakeChat(reply("hi")), session, "hello\nexit\n")
    assert "Continuing without the check" in out and "Stopped: done" in out


def test_model_command_switches_the_model(session, monkeypatch):
    fake = ModelRecorder(reply("one"), reply("two"))
    out = run_cli(monkeypatch, fake, session, "first\n/model fake/other\nsecond\nexit\n")
    assert fake.models == ["fake/model", "fake/other"]
    assert "patchwork [fake/model]> " in out and "patchwork [fake/other]> " in out
    assert all("/model" not in str(m) for m in fake.sent)  # never sent as a request


def test_model_command_asks_again_and_can_keep_the_current_one(session, monkeypatch):
    fake = ModelRecorder(reply("one"), reply("two"))
    stdin = "/model fake/no-tools\n\nfirst\n/model nope\nfake/other\nsecond\nexit\n"
    out = run_cli(monkeypatch, fake, session, stdin)
    assert "does not support tools" in out and "Keeping fake/model" in out and "nope does not exist" in out
    assert fake.models == ["fake/model", "fake/other"]


def test_model_command_alone_shows_the_model(session, monkeypatch):
    out = run_cli(monkeypatch, FakeChat(), session, "/model\nexit\n")
    assert "Current model: fake/model" in out


# ---------------------------------------------------------------- compare-models


def git(repo: Path, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose tagged demo/ differs from its current and uncommitted state."""
    root = tmp_path / "repo"
    (root / "demo/tests").mkdir(parents=True)
    (root / "demo/calc.py").write_text(ORIGINAL)
    (root / "demo/tests/test_calc.py").write_text("def test_it(): pass\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "start")
    git(root, "tag", "before")
    (root / "demo/later.py").write_text("x = 1\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "later")
    (root / "demo/untracked.py").write_text("x = 1\n")
    (root / "acceptance/__pycache__").mkdir(parents=True)
    (root / "acceptance/__pycache__/junk.pyc").write_text("junk")
    (root / "acceptance/test_acceptance.py").write_text("SECRET_ACCEPTANCE = 1\n")
    (root / "request.txt").write_text("double it\n")
    monkeypatch.chdir(root)
    return root


class Runner:
    """Fake test runner: records every call with the files it could see."""

    def __init__(self, log=None, visible=None, acceptance=None):
        self.log = log if log is not None else []
        self.results = {"visible": visible or {}, "acceptance": acceptance or {}}

    def __call__(self, ws, timeout, *paths):  # noqa: F811
        kind = "acceptance" if paths else "visible"
        files = sorted(p.relative_to(ws.root).as_posix() for p in ws.root.rglob("*") if p.is_file())
        self.log.append((kind, ws.root.name, files, paths))
        result = self.results[kind].get(ws.root.name)
        if isinstance(result, Exception):
            raise result
        return result or TestRun(command="", timeout=timeout, status="passed", passed=7)


class TwoModels:
    """fake/model edits the file; fake/other answers without editing. Logs when each was called."""

    def __init__(self, log, fail=None):
        self.log, self.fail, self.sent, self.steps = log, fail, [], {}

    def __call__(self, messages, model, tools=None):
        self.log.append(("chat", model))
        self.sent.append(str(messages))
        if model == self.fail:
            raise ModelError("no credit")
        step = self.steps[model] = self.steps.get(model, 0) + 1
        if model == "fake/model" and step < 3:
            if step == 1:
                return reply(tool_calls=[tool_call("c1", "read_file", path="calc.py")])
            return reply(tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)])
        return reply("done")


def compare(repo, runner, chat, **changes):
    values = dict(
        source=repo / "demo", revision="before", request="double it", models=["fake/model", "fake/other"],
        acceptance=repo / "acceptance", out_root=repo / ".patchwork/model-runs", test_runner=runner,
        chat_fn=chat, max_calls=5,
    )
    return run_models(**{**values, **changes})


def test_each_model_works_on_its_own_clean_copy(repo):
    log = []
    sha, runs = compare(repo, Runner(log), TwoModels(log))
    first, second = runs
    assert [r.folder.name for r in runs] == ["fake__model", "fake__other"]
    assert "(a + b) * 2" in (first.folder / "calc.py").read_text()  # edited, without asking
    assert (second.folder / "calc.py").read_text() == ORIGINAL
    assert (repo / "demo/calc.py").read_text() == ORIGINAL
    for run in runs:  # the tagged files only
        assert not (run.folder / "later.py").exists() and not (run.folder / "untracked.py").exists()
        assert not (run.folder / ".git").exists()
    assert len(sha) == 40
    assert [(r.visible, r.acceptance, r.stop_reason, r.reasons) for r in runs] == [("7/7", "PASS", "done", [])] * 2


def test_acceptance_tests_enter_only_after_both_runs(repo):
    log = []
    chat = TwoModels(log)
    _, runs = compare(repo, Runner(log), chat)
    last_chat = max(i for i, entry in enumerate(log) if entry[0] == "chat")
    for i, entry in enumerate(log):
        if entry[0] == "visible":
            assert not any("acceptance" in f for f in entry[2])
        elif entry[0] == "acceptance":
            assert i > last_chat
            assert entry[2].count("acceptance/test_acceptance.py") == 1 and entry[3] == ("acceptance",)
            assert not any("pycache" in f for f in entry[2])
    after = [(e[0], e[1]) for e in log[last_chat + 1:]]
    assert after == [
        ("visible", "fake__model"), ("acceptance", "fake__model"),
        ("visible", "fake__other"), ("acceptance", "fake__other"),
    ]
    assert not any("SECRET_ACCEPTANCE" in text for text in chat.sent)


def test_same_request_tools_and_call_limit_for_both(repo):
    class Greedy:
        calls = {}

        def __call__(self, messages, model, tools=None):
            self.calls.setdefault(model, []).append((messages[1]["content"], len(tools)))
            return reply(tool_calls=[tool_call("c", "read_file", path="calc.py")])

    chat = Greedy()
    _, runs = compare(repo, Runner(), chat, max_calls=3)
    assert chat.calls["fake/model"] == chat.calls["fake/other"] and len(chat.calls["fake/model"]) == 3
    assert all(r.stop_reason == "call limit reached" and r.reasons == ["run: call limit reached"] for r in runs)


def test_failures_are_reported_with_reasons(repo):
    failed = TestRun("", 60, "failed", passed=5, failed=2, failures=[TestFailure("tests/t.py::test_a", "assert 1 == 2")])
    broken = TestRun("", 60, "error", reason="a test file failed to import")
    runner = Runner(visible={"fake__model": failed, "fake__other": broken},
                    acceptance={"fake__model": failed, "fake__other": broken})
    _, (first, second) = compare(repo, runner, TwoModels([]))
    assert (first.visible, first.acceptance) == ("FAILED 5/7", "FAIL")
    assert any("tests/t.py::test_a: assert 1 == 2" in r for r in first.reasons)
    assert (second.visible, second.acceptance) == ("ERROR", "ERROR")
    assert "acceptance: a test file failed to import" in second.reasons


@pytest.mark.parametrize("status", ["no tests", "timeout", "error"])
def test_acceptance_that_does_not_run_is_an_error(repo, status):
    runner = Runner(acceptance={"fake__model": TestRun("", 60, status, reason="why")})
    _, (first, second) = compare(repo, runner, TwoModels([]))
    assert first.acceptance == "ERROR" and "acceptance: why" in first.reasons
    assert second.acceptance == "PASS"


def test_a_crashing_run_or_test_does_not_lose_the_other_model(repo):
    class Crash(TwoModels):
        def __call__(self, messages, model, tools=None):
            if model == "fake/model":
                raise KeyError("boom")
            return super().__call__(messages, model, tools)

    runner = Runner(visible={"fake__model": TypeError("bad runner")})
    _, (first, second) = compare(repo, runner, Crash([]))
    assert first.stop_reason.startswith("crashed: KeyError") and first.visible == "ERROR"
    assert "visible tests: bad runner" in first.reasons
    assert row_cells(first)[3] == "unavailable" and row_cells(first)[-3:] == ["unavailable"] * 3
    assert (second.visible, second.acceptance) == ("7/7", "PASS")


def test_model_error_is_the_stop_reason(repo):
    _, (first, second) = compare(repo, Runner(), TwoModels([], fail="fake/other"))
    assert second.stop_reason == "model error: no credit"
    assert row_cells(second)[-3:] == ["unavailable"] * 3  # no answered call, so nothing was measured
    assert row_cells(first)[-3:] == ["150", "30", "$0.00030"]


def test_missing_cost_is_unavailable(repo):
    def chat(messages, model, tools=None):
        answer = reply("ok")
        answer.cost = None
        return answer

    _, runs = compare(repo, Runner(), chat)
    assert [row_cells(r)[-3:] for r in runs] == [["50", "10", "unavailable"]] * 2


def test_previous_results_are_kept(repo):
    compare(repo, Runner(), TwoModels([]))
    out = repo / ".patchwork/model-runs"
    (out / "fake__model/mark.txt").write_text("first run")
    compare(repo, Runner(), TwoModels([]))
    old = list(out.glob("fake__model.old-*"))
    assert len(old) == 1 and (old[0] / "mark.txt").exists()
    assert not (out / "fake__model/mark.txt").exists()


def test_a_folder_named_acceptance_made_by_the_model_is_not_mixed_in(repo):
    diff = "--- /dev/null\n+++ b/acceptance/helper.py\n@@ -0,0 +1 @@\n+x = 1\n"
    answers = [reply(tool_calls=[tool_call("c", "apply_diff", diff=diff)]), reply("done"), reply("done")]
    log = []
    _, (first, _) = compare(repo, Runner(log), FakeChat(*answers))
    assert (first.folder / "acceptance/helper.py").exists()
    assert (first.folder / "acceptance_2/test_acceptance.py").exists()
    assert [e[3] for e in log if e[0] == "acceptance"] == [("acceptance_2",), ("acceptance",)]


@pytest.mark.parametrize("change, message", [
    ({"revision": "nope"}, "Unknown git revision"),
    ({"revision": "--help"}, "Unknown git revision"),
    ({"models": ["fake/model", "fake/model"]}, "must be different"),
    ({"request": " "}, "request is empty"),
    ({"acceptance": Path("missing")}, "not found"),
    ({"acceptance": Path("demo/tests")}, "must be outside the workspace"),
    ({"acceptance": Path(".patchwork")}, "No test files"),
])
def test_bad_setups_stop_before_any_model_call(repo, change, message):
    (repo / ".patchwork").mkdir()

    def chat(*args, **kwargs):
        raise AssertionError("a model was called")

    with pytest.raises(SetupError, match=message):
        compare(repo, Runner(), chat, **change)
    assert not (repo / ".patchwork/model-runs").exists()


def test_folder_must_exist_at_the_revision(repo):
    (repo / "newer").mkdir()
    (repo / "newer/a.py").write_text("x = 1\n")
    with pytest.raises(SetupError, match="does not exist at revision"):
        compare(repo, Runner(), TwoModels([]), source=repo / "newer")


def test_safe_folder_names():
    assert safe_name("vendor/name:free") == "vendor__name_free"
    assert "/" not in safe_name("../../x")
    assert safe_name("..") == "model"
    assert folder_names(["a/b", "a__b", "A/B"]) == ["a__b", "a__b-2", "A__B-3"]


def test_table_and_markdown(repo):
    runner = Runner(acceptance={"fake__other": TestRun("", 60, "error", reason="pipe | and\nnewline")})
    sha, runs = compare(repo, runner, TwoModels([]))
    lines = format_table(runs).splitlines()
    assert len(lines) == 4  # header, rule, one row per model
    assert lines[2].split()[:4] == ["fake/model", "7/7", "PASS", "3"]
    assert lines[3].split()[:3] == ["fake/other", "7/7", "ERROR"]
    text = results_markdown(runs, "before", sha, "double it", 5)
    table = [line for line in text.splitlines() if line.startswith("|")]
    assert len(table) == 4 and len({line.count("|") for line in table}) == 1
    assert "before (" + sha[:12] in text and "fake/other: acceptance: pipe | and newline" in text


# ---------------------------------------------------------------- the command


@pytest.fixture
def run_compare(repo, monkeypatch):
    log = []
    monkeypatch.setattr(sandbox, "ensure_image", lambda: None)
    monkeypatch.setattr(sandbox, "run_tests", Runner(log))
    monkeypatch.setattr(cli, "chat", TwoModels(log))

    def invoke(a="fake/model", b="fake/other", stdin="", **options):
        values = {"revision": "before", "request-file": "request.txt", "acceptance": "acceptance/", "max-calls": "12"}
        values.update(options)
        args = [x for key, value in values.items() for x in (f"--{key}", value)]
        return CliRunner().invoke(cli.app, ["compare-models", *args, "--models", a, b], input=stdin), log

    return invoke


def test_compare_models_command(run_compare, repo):
    result, log = run_compare()
    assert result.exit_code == 0, result.output
    assert "→ apply_diff calc.py" in result.output and "Apply this change?" not in result.output
    rows = [line for line in result.output.splitlines() if "7/7" in line]
    assert [r.split()[:3] for r in rows] == [["fake/model", "7/7", "PASS"], ["fake/other", "7/7", "PASS"]]
    saved = (repo / ".patchwork/model-runs/results.md").read_text()
    assert "| fake/model | 7/7 | PASS | 3 | done |" in saved


def test_compare_models_asks_for_replacements(run_compare):
    result, log = run_compare("fake/no-tools", "fake/nothing", "fake/model\nfake/model\nfake/other\n")
    assert result.exit_code == 0, result.output
    assert "fake/no-tools does not support tools" in result.output
    assert "fake/nothing does not exist" in result.output
    assert "fake/model is already in the comparison" in result.output
    assert {e[1] for e in log if e[0] == "chat"} == {"fake/model", "fake/other"}


@pytest.mark.parametrize("options, message", [
    ({"revision": "nope"}, "Unknown git revision"),
    ({"request-file": "missing.txt"}, "missing.txt"),
    ({"acceptance": "nowhere"}, "Acceptance folder not found"),
])
def test_compare_models_bad_input(run_compare, options, message):
    result, log = run_compare(**options)
    assert result.exit_code == 1 and message in result.output and log == []


def test_compare_models_needs_docker_before_spending_money(run_compare, monkeypatch):
    def no_docker():
        raise SandboxError("Docker is not running")

    monkeypatch.setattr(sandbox, "ensure_image", no_docker)
    result, log = run_compare()
    assert result.exit_code == 1 and "Docker is not running" in result.output and log == []


# ---------------------------------------------------------------- sandbox paths and request text


def test_sandbox_can_run_only_some_tests(tmp_path):
    everything = sandbox.docker_command(tmp_path, "n")
    assert sandbox.docker_command(tmp_path, "n", ("acceptance",)) == [*everything, "acceptance"]


def test_request_file_has_the_milestone_5_text():
    text = (Path(__file__).resolve().parents[2] / "request.txt").read_text()
    assert text.startswith("Add support for cached input tokens.") and text.endswith("should print 1.070000.\n")
