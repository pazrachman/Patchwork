"""Shared test setup."""

import pytest

from patchwork import budget, models, tools, tracing
from patchwork.sandbox import TestRun


def _no_sandbox(ws, timeout):
    return TestRun(command="", timeout=timeout, status="error", reason="sandbox disabled in unit tests")


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Tests never send traces: ignore any RESPAN_API_KEY from a local .env, and keep the no-op tracer."""
    monkeypatch.delenv("RESPAN_API_KEY", raising=False)
    yield
    tracing.ensure_disabled_default()


@pytest.fixture(autouse=True)
def fake_model_list(monkeypatch):
    """Unit tests never fetch OpenRouter's model list."""
    listed = [
        {"id": "fake/model", "canonical_slug": "fake/model-20260101", "supported_parameters": ["tools", "seed"]},
        {"id": "fake/other", "supported_parameters": ["tools"]},
        {"id": "fake/no-tools", "supported_parameters": ["seed"]},
    ]
    monkeypatch.setattr(models, "fetch_models", lambda: listed)


@pytest.fixture(autouse=True)
def private_ledger(monkeypatch, tmp_path_factory):
    """Unit tests never touch the real ~/.patchwork/usage.json."""
    path = tmp_path_factory.mktemp("ledger") / "state" / "usage.json"
    monkeypatch.setattr(budget, "ledger_path", lambda: path)
    return path


@pytest.fixture(autouse=True)
def no_docker_by_default(monkeypatch):
    """Unit tests never reach Docker through a tool: the default test runner is a stub.

    Tests pass their own fake runner. The Docker integration tests call patchwork.sandbox
    directly, which this does not affect.
    """
    monkeypatch.setattr(tools, "default_test_runner", _no_sandbox)
