"""Shared test setup."""

import pytest

from patchwork import tools, tracing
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
def no_docker_by_default(monkeypatch):
    """Unit tests never reach Docker through a tool: the default test runner is a stub.

    Tests pass their own fake runner. The Docker integration tests call patchwork.sandbox
    directly, which this does not affect.
    """
    monkeypatch.setattr(tools, "default_test_runner", _no_sandbox)
