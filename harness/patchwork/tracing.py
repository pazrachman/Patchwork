"""Optional Respan tracing. Does nothing unless RESPAN_API_KEY is set.

Spans come only from the decorators on run_agent (workflow), llm.chat (task) and
execute_tool (tool). Auto-instrumentation is off, so no HTTP-level spans are made for the
OpenRouter request and its Authorization header can't end up in a trace. API keys are read
from the environment and are never passed as function arguments, so they never appear in
a span's input.

Why the disabled default: the respan decorators fetch a process-wide RespanTracer singleton
on every call. If nothing has created it yet, the first decorated call builds one with the
library defaults: enabled, and auto-instrumenting httpx, requests and others. To keep
"no key" meaning "no tracing at all", importing this module installs a disabled tracer
(its spans are no-ops). init_tracing() swaps it for a real one only when a key is set.
Modules that use the decorators import them from here, so this always runs first.

Span names: the decorators give every span of a kind the same name, so the decorated
functions rename their own span at runtime ("tool: search", "model call 2") with
name_current_span() and name_model_call_span().
"""

import logging
import os

from respan_tracing import RespanTelemetry, get_client, task, tool, workflow
from respan_tracing.core.tracer import RespanTracer

__all__ = ["init_tracing", "name_current_span", "name_model_call_span", "task", "tool", "workflow"]

log = logging.getLogger(__name__)

_telemetry: RespanTelemetry | None = None
_model_calls: tuple[str | None, int] = (None, 0)  # (trace id, model calls made in that trace)


def ensure_disabled_default() -> None:
    """Install a no-op tracer unless one already exists."""
    if RespanTracer._instance is None:
        RespanTracer(is_enabled=False, is_auto_instrument=False)


ensure_disabled_default()


def init_tracing() -> bool:
    """Start Respan tracing once if RESPAN_API_KEY is set. Returns True when tracing is on."""
    global _telemetry
    if _telemetry is not None:
        return True
    api_key = os.environ.get("RESPAN_API_KEY", "").strip()
    if not api_key:
        log.debug("RESPAN_API_KEY not set; tracing disabled")
        return False

    current = RespanTracer._instance
    if current is not None and not current.is_enabled:
        RespanTracer.reset_instance()  # drop the disabled default so the real tracer can start
    try:
        _telemetry = RespanTelemetry(
            app_name="patchwork", api_key=api_key, is_auto_instrument=False,
            log_level="WARNING",  # keep Respan's startup messages out of the terminal
        )
    except Exception:  # tracing must never stop Patchwork from running
        log.exception("Could not start Respan tracing; continuing without it")
        RespanTracer.reset_instance()
        ensure_disabled_default()
        return False
    log.info("Respan tracing enabled")
    return True


def _tracing_enabled() -> bool:
    tracer = RespanTracer._instance
    return tracer is not None and tracer.is_enabled


def name_current_span(name: str) -> None:
    """Rename the active span. A no-op when tracing is off (no warnings, no client created)."""
    if not _tracing_enabled():
        return
    try:
        get_client().update_current_span(name=name)
    except Exception:  # tracing must never break a tool or model call
        log.debug("Could not rename span to %r", name, exc_info=True)


def name_model_call_span() -> None:
    """Rename the active model call span to "model call <n>", n counting from 1 within its trace."""
    global _model_calls
    if not _tracing_enabled():
        return
    try:
        trace_id = get_client().get_current_trace_id()
    except Exception:
        log.debug("Could not read the current trace id", exc_info=True)
        return
    last_trace, count = _model_calls
    count = count + 1 if trace_id is not None and trace_id == last_trace else 1
    _model_calls = (trace_id, count)
    name_current_span(f"model call {count}")
