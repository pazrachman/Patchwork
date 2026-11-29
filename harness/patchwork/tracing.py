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
"""

import logging
import os

from respan_tracing import RespanTelemetry, task, tool, workflow
from respan_tracing.core.tracer import RespanTracer

__all__ = ["init_tracing", "task", "tool", "workflow"]

log = logging.getLogger(__name__)

_telemetry: RespanTelemetry | None = None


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
