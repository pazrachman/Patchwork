"""Check a model ID against OpenRouter's public model list (no API key needed)."""

import difflib
import logging
from dataclasses import dataclass
from typing import Callable

import httpx

log = logging.getLogger(__name__)

MODELS_URL = "https://openrouter.ai/api/v1/models"
MODELS_TIMEOUT = 20

# Routing shortcuts that work on any model and are not listed separately.
ROUTING_SUFFIXES = (":nitro", ":floor", ":online", ":exacto")

OK, MISSING, NO_TOOLS, UNKNOWN = "ok", "missing", "no tools", "unknown"


class ModelListError(Exception):
    """The model list could not be fetched or read."""


@dataclass(frozen=True)
class ModelCheck:
    model_id: str
    status: str  # ok / missing / no tools / unknown (the list could not be read)
    reason: str = ""  # empty when ok

    @property
    def rejected(self) -> bool:
        """The model is known not to work. An unreadable list is no evidence against a model."""
        return self.status in (MISSING, NO_TOOLS)


def fetch_models() -> list[dict]:
    """Every model OpenRouter lists. Sends no key."""
    try:
        response = httpx.get(MODELS_URL, timeout=MODELS_TIMEOUT)
        response.raise_for_status()
        models = response.json()["data"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise ModelListError(f"could not read OpenRouter's model list ({exc or type(exc).__name__})") from exc
    if not isinstance(models, list):
        raise ModelListError("could not read OpenRouter's model list (unexpected format)")
    return [m for m in models if isinstance(m, dict) and isinstance(m.get("id"), str)]


def find_model(models: list[dict], model_id: str) -> dict | None:
    for suffix in ROUTING_SUFFIXES:
        model_id = model_id.removesuffix(suffix)
    for key in ("id", "canonical_slug"):  # OpenRouter accepts the dated name too
        for model in models:
            if model.get(key) == model_id:
                return model
    return None


def check_model(model_id: str, need_tools: bool = True, fetch: Callable[[], list[dict]] | None = None) -> ModelCheck:
    """Does the model exist, and does it support tools? Never raises."""
    model_id = model_id.strip()
    if not model_id:
        return ModelCheck(model_id, MISSING, "No model ID was given.")
    try:
        models = (fetch or fetch_models)()
    except ModelListError as exc:
        log.warning("Model check for %s skipped: %s", model_id, exc)
        return ModelCheck(model_id, UNKNOWN, f"Could not check {model_id}: {exc}.")
    found = find_model(models, model_id)
    if found is None:
        close = difflib.get_close_matches(model_id, [m["id"] for m in models], n=3, cutoff=0.6)
        hint = f" Similar IDs: {', '.join(close)}." if close else ""
        check = ModelCheck(model_id, MISSING, f"Model {model_id} does not exist on OpenRouter.{hint}")
    elif need_tools and "tools" not in (found.get("supported_parameters") or []):
        check = ModelCheck(
            model_id, NO_TOOLS,
            f"Model {model_id} does not support tools, which Patchwork's agent needs to read and edit files.",
        )
    else:
        check = ModelCheck(model_id, OK)
    log.info("Model check: %s -> %s", model_id, check.status)
    return check
