"""Respan tracing: off without a key, and API keys never reach a span (no network)."""

import httpx
import pytest
from respan_tracing import RespanTelemetry
from respan_tracing.core.tracer import RespanTracer
from respan_tracing.testing import UNREACHABLE_BASE_URL, capture_exported_spans

from patchwork import llm, tracing
from patchwork.agent import run_agent
from patchwork.workspace import Workspace

SECRET = "sk-or-SECRET-DO-NOT-TRACE"
TRACE_SECRET = "respan-SECRET-DO-NOT-TRACE"


def test_tracer_is_disabled_by_default():
    # Importing patchwork installs a no-op tracer, so decorated calls never auto-instrument.
    assert RespanTracer._instance is not None
    assert RespanTracer._instance.is_enabled is False


def test_init_tracing_does_nothing_without_key(monkeypatch):
    monkeypatch.setattr(tracing, "_telemetry", None)
    created = []
    monkeypatch.setattr(tracing, "RespanTelemetry", lambda **kw: created.append(kw))
    assert tracing.init_tracing() is False
    assert created == []
    assert RespanTracer._instance.is_enabled is False


def test_init_tracing_starts_once_with_key(monkeypatch):
    monkeypatch.setattr(tracing, "_telemetry", None)
    monkeypatch.setenv("RESPAN_API_KEY", TRACE_SECRET)
    created = []
    monkeypatch.setattr(tracing, "RespanTelemetry", lambda **kw: created.append(kw) or object())
    assert tracing.init_tracing() is True
    assert tracing.init_tracing() is True
    assert len(created) == 1
    assert created[0]["app_name"] == "patchwork"
    assert created[0]["is_auto_instrument"] is False


def _fake_openrouter(responses):
    """Stand-in for httpx.post that returns canned OpenRouter replies, in order."""
    def post(url, headers, json, timeout):
        assert headers["Authorization"] == f"Bearer {SECRET}"  # the key is still sent to OpenRouter
        return httpx.Response(200, json=responses.pop(0), request=httpx.Request("POST", url))
    return post


def _message(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


def test_spans_are_created_and_never_contain_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    root = tmp_path / "ws"
    root.mkdir()
    ws = Workspace(root)
    ws.write("calc.py", "x = 1\n")
    read = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "calc.py"}'}}
    monkeypatch.setattr(llm.httpx, "post", _fake_openrouter([_message(tool_calls=[read]), _message("done")]))

    def make(on_export):
        RespanTracer.reset_instance()  # replace the disabled default, as init_tracing does
        return RespanTelemetry(
            app_name="patchwork", api_key=TRACE_SECRET, base_url=UNREACHABLE_BASE_URL,
            is_auto_instrument=False, span_postprocess_callback=on_export,
        )

    with capture_exported_spans(make) as (_, spans):
        result = run_agent(ws, "fake/model", "read it", 3, lambda d: True)
    assert result.stop_reason == "done"

    names = [s.name for s in spans]
    assert any("agent_run" in n for n in names), names
    assert "model call 1" in names and "model call 2" in names, names
    assert "tool: read_file" in names, names
    assert not any("model_call" in n or "tool_call" in n for n in names), names

    dumped = " ".join(f"{k}={v}" for s in spans for k, v in (s.attributes or {}).items())
    assert "read it" in dumped  # inputs really are captured, so the check below means something
    assert SECRET not in dumped
    assert TRACE_SECRET not in dumped
    assert "Bearer" not in dumped
