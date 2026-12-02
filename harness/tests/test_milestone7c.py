"""Milestone 7c: Budget Guard. Fake chat, fake prices, a temporary ledger: no network."""

import json
import math
import threading
from datetime import datetime, timedelta

import pytest
from typer.testing import CliRunner

from patchwork import budget, cli, models, sandbox
from patchwork.agent import run_agent
from patchwork.budget import (
    BudgetError, BudgetGuard, Ledger, LedgerError, Price, PriceBook, estimate_cost, estimate_tokens, money,
)
from patchwork.edits import propose_edit
from patchwork.llm import ModelError
from test_milestone3 import FakeChat, GOOD_DIFF, ORIGINAL, approve_all, reply, run_cli, tool_call, ws  # noqa: F401
from test_milestone7b import Runner, TwoModels, repo, session  # noqa: F401

HELLO = [{"role": "user", "content": "x" * 400}]  # 100 tokens


class FixedPrices:
    def __init__(self, prompt=0.001, completion=0.0001):
        self.price = Price(prompt, completion)  # HELLO: 100 * 0.001 + 2000 * 0.0001 = 0.3

    def get(self, model):
        return self.price


class NoPrices:
    def get(self, model):
        raise BudgetError("budget can't be checked: no price")


def guard(limit=None, prices=None):
    return BudgetGuard(limit, prices=prices or FixedPrices())


def paid(cost, *args, **kwargs):
    answer = reply(*args, **kwargs)
    answer.cost = cost
    return answer


@pytest.fixture
def priced_models(monkeypatch):
    """A model list with prices. Each call is estimated at 2000 * 0.000005 = $0.01 (input is free)."""
    calls = []
    pricing = {"prompt": "0", "completion": "0.000005"}
    listed = [
        {"id": m, "supported_parameters": ["tools"], "pricing": pricing} for m in ("fake/model", "fake/other")
    ]
    monkeypatch.setattr(models, "fetch_models", lambda: calls.append(1) or listed)
    return calls


# ---------------------------------------------------------------- estimate math and prices


@pytest.mark.parametrize("chars, tokens", [(0, 0), (1, 1), (4, 1), (5, 2), (400, 100)])
def test_four_characters_are_one_token(chars, tokens):
    assert estimate_tokens([{"role": "user", "content": "x" * chars}]) == tokens


def test_estimate_counts_every_message_and_tool_call_arguments():
    messages = [
        {"role": "system", "content": "x" * 40},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "", "type": "", "function": {"name": "y" * 8, "arguments": "z" * 32}}]},
        {"role": "tool", "content": "x" * 20},
        {"role": "user", "content": [{"text": "x" * 20}]},
    ]
    assert estimate_tokens(messages) == (40 + 8 + 32 + 20 + 20) // 4


def test_estimate_cost_is_input_plus_2000_output_tokens():
    assert estimate_cost(HELLO, Price(0.001, 0.0001)) == pytest.approx(100 * 0.001 + 2000 * 0.0001)
    assert estimate_cost(HELLO, Price(0, 0)) == 0


def test_prices_are_read_once_per_session(priced_models):
    prices = PriceBook()
    assert prices.get("fake/model") == Price(0.0, 0.000005)
    prices.get("fake/other")
    assert len(priced_models) == 1


def test_failed_price_fetch_is_tried_again(monkeypatch):
    def fail():
        raise models.ModelListError("offline")

    prices = PriceBook()
    with monkeypatch.context() as m:
        m.setattr(models, "fetch_models", fail)
        with pytest.raises(BudgetError, match="offline"):
            prices.get("fake/model")
    monkeypatch.setattr(models, "fetch_models", lambda: [{"id": "a", "pricing": {"prompt": "1", "completion": "2"}}])
    assert prices.get("a") == Price(1, 2)


@pytest.mark.parametrize("pricing", [
    None, {}, {"prompt": "1"}, {"prompt": "-1", "completion": "-1"}, {"prompt": "x", "completion": "1"},
    {"prompt": "nan", "completion": "1"}, {"prompt": None, "completion": None},
])
def test_unusable_prices_are_unknown(monkeypatch, pricing):
    monkeypatch.setattr(models, "fetch_models", lambda: [{"id": "a", "pricing": pricing}])
    with pytest.raises(BudgetError, match="no fixed price for a"):
        PriceBook().get("a")
    with pytest.raises(BudgetError, match="no fixed price for other"):
        PriceBook().get("other")


@pytest.mark.parametrize("value, text", [
    (0, "$0.00"), (0.05, "$0.05"), (1, "$1.00"), (0.00123, "$0.00123"), (12.5, "$12.50"), (0.1 + 0.2, "$0.30"),
])
def test_money(value, text):
    assert money(value) == text


# ---------------------------------------------------------------- stopping


def test_call_that_would_go_over_is_not_made():
    g = guard(0.5)
    called = []
    chat = g.wrap(lambda messages, model: called.append(1) or paid(0.25))
    chat(HELLO, "m")  # 0 + 0.3 fits
    with pytest.raises(BudgetError) as stop:  # 0.25 + 0.3 does not
        chat(HELLO, "m")
    assert str(stop.value) == "budget limit reached ($0.25 / $0.50)"
    assert len(called) == 1 and g.spent == 0.25


def test_reaching_the_limit_exactly_is_allowed():
    g = guard(0.9)
    g.spent = 0.1 + 0.2 + 0.3  # 0.6000000000000001
    g.check(HELLO, "m")
    g.spent += 0.001
    with pytest.raises(BudgetError):
        g.check(HELLO, "m")


def test_free_models_run_on_a_zero_budget():
    g = guard(0, FixedPrices(0, 0))
    g.check(HELLO, "m")
    with pytest.raises(BudgetError):
        guard(0).check(HELLO, "m")


def test_unknown_price_stops_only_when_there_is_a_limit():
    with pytest.raises(BudgetError, match="can't be checked"):
        guard(1, NoPrices()).check(HELLO, "m")
    guard(None, NoPrices()).check(HELLO, "m")


@pytest.mark.parametrize("limit", [-1, math.nan, math.inf])
def test_meaningless_limits_are_refused(limit):
    with pytest.raises(ValueError):
        guard(limit)


def test_agent_stops_with_the_budget_reason(ws):  # noqa: F811
    g = BudgetGuard(0.5, prices=FixedPrices(0, 0.0001))  # every call is estimated at 0.2
    fake = FakeChat(
        paid(0.2, tool_calls=[tool_call("c1", "read_file", path="calc.py")]),
        paid(0.2, tool_calls=[tool_call("c2", "apply_diff", diff=GOOD_DIFF)]),
    )
    events = []
    result = run_agent(ws, "m", "double it", 8, approve_all, fake, on_event=events.append, budget=g)
    assert result.stop_reason == "budget limit reached ($0.40 / $0.50)"
    assert result.calls == 2 and len(fake.sent) == 2  # the third call was not made, counted or shown
    assert [e.call_number for e in events if e.kind == "model_call"] == [1, 2]
    assert "(a + b) * 2" in ws.read("calc.py") and result.edits == 1  # work done so far stays
    assert result.usage.cost == pytest.approx(0.4)
    assert len(g.ledger.read()) == 2


def test_agent_can_be_stopped_before_its_first_call(ws):  # noqa: F811
    result = run_agent(ws, "m", "x", 8, approve_all, FakeChat(), budget=guard(0.01))
    assert result.stop_reason == "budget limit reached ($0.00 / $0.01)" and result.calls == 0


def test_diff_mode_retries_are_stopped_too(ws):  # noqa: F811
    g = BudgetGuard(0.5, prices=FixedPrices(0, 0.0001))
    chat = g.wrap(lambda messages, model: paid(0.4, "no diff here"))
    proposal = propose_edit(ws, "m", "x", "calc.py", "diff", 3, chat_fn=chat)
    assert proposal.error == "budget limit reached ($0.40 / $0.50)" and proposal.usage.calls == 1


# ---------------------------------------------------------------- recording


def test_reported_cost_is_recorded_with_tokens():
    g = guard()
    answer = paid(0.02)
    answer.reasoning_tokens = 7
    g.record(HELLO, "fake/model", answer)
    [record] = Ledger().read()
    moment = datetime.fromisoformat(record.pop("time"))
    assert abs(datetime.now().astimezone() - moment) < timedelta(minutes=1)
    assert record == {
        "model": "fake/model", "input_tokens": 50, "output_tokens": 10, "reasoning_tokens": 7,
        "cost": 0.02, "estimated": False,
    }
    assert g.spent == 0.02


def test_free_calls_are_real_costs_not_estimates():
    g = guard()
    g.record(HELLO, "m", paid(0))
    assert (Ledger().read()[0]["cost"], Ledger().read()[0]["estimated"]) == (0, False)


@pytest.mark.parametrize("cost", [None, -1, math.nan, "free", True])
def test_missing_cost_is_estimated_and_marked(cost):
    g = guard()
    g.record(HELLO, "m", paid(cost))
    [record] = Ledger().read()
    assert record["cost"] == pytest.approx(0.3) and record["estimated"] is True
    assert g.spent == pytest.approx(0.3)


def test_call_without_cost_or_price_is_recorded_as_unknown():
    g = guard(None, NoPrices())
    g.record(HELLO, "m", paid(None))
    assert (Ledger().read()[0]["cost"], g.spent) == (None, 0)


def test_failed_calls_are_not_recorded():
    def fail(messages, model):
        raise ModelError("HTTP 500")

    with pytest.raises(ModelError):
        guard(1).wrap(fail)(HELLO, "m")
    assert Ledger().read() == []


def test_ledger_write_error_does_not_lose_the_limit(monkeypatch):
    def fail(self, record):
        raise LedgerError("disk full")

    monkeypatch.setattr(Ledger, "append", fail)
    g = guard(0.5)
    g.wrap(lambda m, n: paid(0.4))(HELLO, "m")
    assert g.ledger_error == "disk full"
    with pytest.raises(BudgetError):
        g.check(HELLO, "m")


# ---------------------------------------------------------------- 80% warning


@pytest.mark.parametrize("spent, warns", [(0, False), (0.79, False), (0.8, False), (0.81, True), (1.2, True)])
def test_warning_after_80_percent(spent, warns):
    g = guard(1)
    g.spent = spent
    assert bool(g.warning()) is warns
    assert g.warning() is None  # at most once


def test_no_limit_no_status_and_no_warning():
    g = guard()
    g.spent = 100
    assert g.status() is None and g.warning() is None


@pytest.mark.parametrize("spent, text", [
    (0, "budget: $0.00 / $0.50 (0%)"), (0.145, "budget: $0.145 / $0.50 (29%)"), (0.4999, "budget: $0.4999 / $0.50 (99%)"),
    (0.6, "budget: $0.60 / $0.50 (120%)"),
])
def test_status(spent, text):
    g = guard(0.5)
    g.spent = spent
    assert g.status() == text


# ---------------------------------------------------------------- ledger


def record(model="m", cost=0.1, when=None, estimated=False):
    when = when or datetime.now().astimezone()
    return {"time": when.isoformat(), "model": model, "cost": cost, "estimated": estimated,
            "input_tokens": 1, "output_tokens": 1, "reasoning_tokens": None}


def test_default_ledger_is_in_the_home_folder(monkeypatch, tmp_path):
    monkeypatch.undo()  # the real ledger_path
    assert budget.ledger_path() == budget.Path.home() / ".patchwork" / "usage.json"


def test_ledger_write_and_read(tmp_path):
    ledger = Ledger(tmp_path / "new" / "usage.json")
    assert ledger.read() == []
    first, second = record("a"), record("b", None)
    ledger.append(first)
    ledger.append(second)
    assert Ledger(ledger.path).read() == [first, second]
    assert not list(ledger.path.parent.glob("*.tmp"))


@pytest.mark.parametrize("text", ["{not json", "{}", "[1]", '[{"time": "x", "model": "m", "cost": 1}]'])
def test_damaged_ledger_is_kept_and_a_new_one_started(tmp_path, text):
    ledger = Ledger(tmp_path / "usage.json")
    ledger.path.write_text(text)
    with pytest.raises(LedgerError, match="damaged"):
        ledger.read()
    ledger.append(record())
    assert len(ledger.read()) == 1
    [kept] = tmp_path.glob("usage.json.damaged-*")
    assert kept.read_text() == text


def test_parallel_writers_lose_nothing(tmp_path):
    path = tmp_path / "usage.json"
    threads = [
        threading.Thread(target=lambda n=n: [Ledger(path).append(record(f"m{n}")) for _ in range(5)]) for n in range(4)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(Ledger(path).read()) == 20


def test_totals_today_last_seven_days_and_per_model(tmp_path):
    ledger = Ledger(tmp_path / "usage.json")
    now = datetime(2026, 12, 2, 12, 0).astimezone()
    midnight = now.replace(hour=0)
    for item in (
        record("a", 1.0, now),
        record("b", 0.5, midnight, estimated=True),
        record("a", 0.25, midnight - timedelta(seconds=1)),  # yesterday
        record("a", 2.0, midnight - timedelta(days=6)),  # the first of the seven days
        record("c", 4.0, midnight - timedelta(days=6, seconds=1)),  # too old for the week
        record("b", None, now),
    ):
        ledger.append(item)
    report = ledger.report(now)
    assert (report.today.cost, report.today.calls, report.today.estimated, report.today.unknown) == (1.5, 3, 0.5, 1)
    assert (report.week.cost, report.week.calls) == (3.75, 5)
    assert [(m, t.cost, t.calls) for m, t in report.per_model.items()] == [("c", 4, 1), ("a", 3.25, 3), ("b", 0.5, 2)]


# ---------------------------------------------------------------- CLI: run


def test_run_without_budget_shows_no_limit_but_fills_the_ledger(session, monkeypatch):  # noqa: F811
    out = run_cli(monkeypatch, FakeChat(reply("ok")), session, "hello\nexit\n")
    assert "budget: no limit" in out and "budget: $" not in out
    assert [(r["model"], r["cost"]) for r in Ledger().read()] == [("fake/model", 0.0001)]


def test_run_shows_the_budget_and_warns_once_after_80_percent(session, monkeypatch, priced_models):  # noqa: F811
    fake = FakeChat(paid(0.05, "one"), paid(0.035, "two"), paid(0.001, "three"))
    out = run_cli(monkeypatch, fake, session, "a\nb\nc\nexit\n", "--budget", "0.1")
    assert "budget: $0.10" in out[: out.index("patchwork [")]  # banner
    assert "| budget: $0.05 / $0.10 (50%)" in out and "| budget: $0.085 / $0.10 (85%)" in out
    assert out.count("Warning: more than 80% of the budget is spent") == 1
    assert out.index("(50%)") < out.index("(85%)") < out.index("Warning: more than 80%") < out.index("(86%)")


def test_run_prints_the_budget_stop_like_the_call_limit(session, monkeypatch, priced_models):  # noqa: F811
    fake = FakeChat(paid(0.02, tool_calls=[tool_call("c1", "read_file", path="calc.py")]))
    out = run_cli(monkeypatch, fake, session, "a\nb\nexit\n", "--budget", "0.025")
    assert "Stopped: budget limit reached ($0.02 / $0.025) | model calls: 1/8" in out
    assert "Stopped: budget limit reached ($0.02 / $0.025) | model calls: 0/8" in out  # the next request too


def test_budget_covers_diff_mode_and_new_files(session, monkeypatch, tmp_path, priced_models):  # noqa: F811
    out = run_cli(monkeypatch, FakeChat(), session, "x\nexit\n", "-e", "diff", "--budget", "0.001")
    assert "Edit failed: budget limit reached ($0.00 / $0.001)" in out
    (tmp_path / "empty").mkdir()
    out = run_cli(monkeypatch, FakeChat(), session, "x\nexit\n", "-w", str(tmp_path / "empty"), "--budget", "0.001")
    assert "Failed: budget limit reached ($0.00 / $0.001)" in out


def test_budget_command_in_a_session(session, monkeypatch, priced_models):  # noqa: F811
    fake = FakeChat(paid(0.02, "ok"))
    out = run_cli(monkeypatch, fake, session, "hello\n/budget\nexit\n", "--budget", "0.1")
    assert "This session: budget: $0.02 / $0.10 (20%)" in out
    assert "Today:       $0.02 (1 call)" in out and "fake/model  $0.02 (1 call)" in out
    assert len(fake.sent) == 1  # /budget is not sent to the model


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "lots"])
def test_bad_budget_values_are_refused(session, value):  # noqa: F811
    result = CliRunner().invoke(cli.app, ["run", "-w", str(session.root), "-m", "fake/model", "--budget", value])
    assert result.exit_code == 2


# ---------------------------------------------------------------- CLI: patchwork budget and compare-models


def test_patchwork_budget_command(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    empty = CliRunner().invoke(cli.app, ["budget"])
    assert empty.exit_code == 0 and "no model calls recorded yet" in empty.output
    for item in (record("a/x", 0.5), record("a/x", 0.25, estimated=True), record("b/long-name", None)):
        Ledger().append(item)
    out = CliRunner().invoke(cli.app, ["budget"]).output
    assert "Today:       $0.75 (3 calls), of which $0.25 estimated, 1 with unknown cost" in out
    assert "Last 7 days: $0.75 (3 calls)" in out
    assert "  a/x          $0.75 (2 calls), of which $0.25 estimated" in out
    Ledger().path.write_text("{oops")
    broken = CliRunner().invoke(cli.app, ["budget"])
    assert broken.exit_code == 1 and "damaged" in broken.output


def run_compare(repo, monkeypatch, chat, *extra):  # noqa: F811
    monkeypatch.setattr(sandbox, "ensure_image", lambda: None)
    monkeypatch.setattr(sandbox, "run_tests", Runner())
    monkeypatch.setattr(cli, "chat", chat)
    return CliRunner().invoke(cli.app, [
        "compare-models", "--revision", "before", "--request-file", "request.txt", "--acceptance", "acceptance",
        "--models", "fake/model", "fake/other", *extra,
    ])


def test_compare_models_shares_one_budget(repo, monkeypatch, priced_models):  # noqa: F811
    class Paid(TwoModels):
        def __call__(self, messages, model, tools=None):
            answer = super().__call__(messages, model, tools)
            answer.cost = 0.03
            return answer

    result = run_compare(repo, monkeypatch, Paid([]), "--budget", "0.095")
    out = result.output
    assert result.exit_code == 0, out
    assert "budget: $0.095 for both models together" in out
    assert "Warning: more than 80%" in out[: out.index("=== fake/other")]  # right after the first model
    rows = {line.split()[0]: line for line in out.splitlines() if "7/7" in line}
    assert " done " in rows["fake/model"]
    assert "budget limit reached ($0.09 / $0.095)" in rows["fake/other"]
    assert "budget limit reached" in (repo / ".patchwork/model-runs/results.md").read_text()
    assert (repo / ".patchwork/model-runs/fake__other/calc.py").read_text() == ORIGINAL


def test_compare_models_without_budget(repo, monkeypatch, priced_models):  # noqa: F811
    result = run_compare(repo, monkeypatch, TwoModels([]))
    assert result.exit_code == 0 and "budget: no limit" in result.output
    assert {r["model"] for r in Ledger().read()} == {"fake/model", "fake/other"}


def test_ledger_file_is_plain_json():
    guard().record(HELLO, "m", paid(0.1))
    assert isinstance(json.loads(Ledger().path.read_text()), list)
