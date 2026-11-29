"""Shared test setup."""

import pytest

from patchwork import tracing


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Tests never send traces: ignore any RESPAN_API_KEY from a local .env, and keep the no-op tracer."""
    monkeypatch.delenv("RESPAN_API_KEY", raising=False)
    yield
    tracing.ensure_disabled_default()
