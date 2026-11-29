"""Direct calls to the OpenRouter chat completions API (no SDK)."""

import logging
import os
import time
from dataclasses import dataclass

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}

# Never log request headers: they contain the API key.
log = logging.getLogger(__name__)


class ModelError(Exception):
    """Raised when the model call fails or returns something unusable."""


@dataclass
class ChatResult:
    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    cost: float | None  # USD, when OpenRouter reports it
    elapsed: float  # seconds, including retries
    attempts: int
    reasoning_tokens: int | None = None


def chat(messages: list[dict], model: str, timeout: float = 120.0, max_retries: int = 2) -> ChatResult:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ModelError("OPENROUTER_API_KEY is not set (see .env.example)")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Title": "Patchwork",
    }
    payload = {
        "model": model,
        "messages": messages,
        "usage": {"include": True},  # ask OpenRouter to report token counts and cost
    }

    start = time.perf_counter()
    last_error = "unknown error"
    for attempt in range(1, max_retries + 2):
        try:
            response = httpx.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            last_error = f"network error: {exc}"
        else:
            if response.status_code == 200:
                result = _parse_response(response.json(), model, start, attempt)
                log.info(
                    "model=%s in=%s out=%s cost=%s time=%.1fs attempts=%d",
                    result.model, result.prompt_tokens, result.completion_tokens,
                    result.cost, result.elapsed, attempt,
                )
                return result
            last_error = f"HTTP {response.status_code}: {_error_message(response)}"
            if response.status_code not in RETRY_STATUS_CODES:
                log.error("Model call to %s failed: %s", model, last_error)
                break
        log.warning("Attempt %d to %s failed: %s", attempt, model, last_error)
        if attempt <= max_retries:
            time.sleep(2 ** attempt)

    raise ModelError(f"Model call failed after retries ({last_error})")


def _parse_response(data: dict, model: str, start: float, attempts: int) -> ChatResult:
    if "error" in data:
        raise ModelError(f"OpenRouter error: {data['error']}")
    try:
        content = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"Unexpected response shape: {exc}") from exc

    usage = data.get("usage") or {}
    return ChatResult(
        content=content,
        model=data.get("model", model),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost=usage.get("cost"),
        elapsed=time.perf_counter() - start,
        attempts=attempts,
        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    )


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", response.text))[:300]
    except ValueError:
        return response.text[:300]
