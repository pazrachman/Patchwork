"""Budget Guard: a ledger of what every model call cost, and an optional spending limit.

The ledger is ~/.patchwork/usage.json, outside the repo and shared by every workspace: one record
per answered model call. A limit (--budget) covers one command: one `run` session, or both models
of one `compare-models`. Before each call the guard estimates its cost; a call that could take the
spending over the limit is not made. The estimate is rough (see estimate_tokens), so a call that
writes far more than OUTPUT_TOKENS can still end slightly over the limit; the next one is stopped.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import models
from .llm import ChatResult, ModelError

try:
    import fcntl
except ImportError:  # not available on Windows: no locking between processes there
    fcntl = None

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
OUTPUT_TOKENS = 2000  # output expected from one call, at most
WARN_AT = 0.8  # share of the limit
STOP_BUDGET = "budget limit reached"
_ROUNDING = 1e-12  # float noise must not turn "exactly the limit" into "over the limit"


class BudgetError(ModelError):
    """A model call was not made because of the budget. The message is the stop reason."""


class LedgerError(Exception):
    """The ledger can't be read or written."""


def money(value: float) -> str:
    """'$0.05', '$0.00123': at least two decimals, and more only when they are needed."""
    text = f"{value:.6f}".rstrip("0")
    whole, decimals = text.split(".")
    return f"${whole}.{decimals.ljust(2, '0')}"


# ---------------------------------------------------------------- prices and estimates


@dataclass(frozen=True)
class Price:
    prompt: float  # USD per token
    completion: float


def _price(pricing) -> Price | None:
    try:
        price = Price(float(pricing["prompt"]), float(pricing["completion"]))
    except (KeyError, TypeError, ValueError):
        return None
    # Routers list -1: the price depends on the model they pick.
    ok = all(math.isfinite(v) and v >= 0 for v in (price.prompt, price.completion))
    return price if ok else None


class PriceBook:
    """Prices from OpenRouter's model list, fetched once (a failed fetch is tried again)."""

    def __init__(self):
        self._models: list[dict] | None = None

    def get(self, model: str) -> Price:
        """Raises BudgetError when the price is unknown."""
        if self._models is None:
            try:
                self._models = models.fetch_models()
            except models.ModelListError as exc:
                raise BudgetError(f"budget can't be checked: {exc}") from exc
        found = models.find_model(self._models, model)
        price = _price(found.get("pricing")) if found else None
        if price is None:
            raise BudgetError(f"budget can't be checked: OpenRouter lists no fixed price for {model}")
        return price


def _text_chars(value) -> int:
    """Characters of every string inside a message part (content, tool call names, arguments)."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_text_chars(v) for v in value.values())
    if isinstance(value, list):
        return sum(_text_chars(v) for v in value)
    return 0


def estimate_tokens(messages: list[dict]) -> int:
    """Rough input size: 4 characters of message text are about 1 token."""
    chars = sum(_text_chars(m.get("content")) + _text_chars(m.get("tool_calls")) for m in messages)
    return math.ceil(chars / CHARS_PER_TOKEN)


def estimate_cost(messages: list[dict], price: Price) -> float:
    return estimate_tokens(messages) * price.prompt + OUTPUT_TOKENS * price.completion


def _reported_cost(reply: ChatResult) -> float | None:
    cost = reply.cost
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        return None
    return float(cost)


# ---------------------------------------------------------------- ledger


def ledger_path() -> Path:
    return Path.home() / ".patchwork" / "usage.json"


@dataclass
class Total:
    cost: float = 0.0
    calls: int = 0
    estimated: float = 0.0  # the part of cost that is estimated
    unknown: int = 0  # calls with no cost at all

    def add(self, record: dict) -> None:
        self.calls += 1
        if record["cost"] is None:
            self.unknown += 1
            return
        self.cost += record["cost"]
        if record.get("estimated"):
            self.estimated += record["cost"]


@dataclass
class Report:
    today: Total = field(default_factory=Total)
    week: Total = field(default_factory=Total)  # today and the six days before it
    per_model: dict[str, Total] = field(default_factory=dict)  # all time, most expensive first


def _valid(record) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("model"), str):
        return False
    cost = record.get("cost")
    if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost)):
        return False
    try:
        return datetime.fromisoformat(record["time"]).tzinfo is not None
    except (KeyError, TypeError, ValueError):
        return False


class Ledger:
    def __init__(self, path: Path | None = None):
        self.path = path or ledger_path()

    def read(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise LedgerError(f"Could not read {self.path}: {exc}") from exc
        except ValueError as exc:
            raise LedgerError(f"{self.path} is damaged: {exc}") from exc
        if not isinstance(data, list) or not all(_valid(r) for r in data):
            raise LedgerError(f"{self.path} is damaged: it is not a list of usage records")
        return data

    def append(self, record: dict) -> None:
        """Add one record. A damaged file is kept under another name, never overwritten."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._locked():
                try:
                    records = self.read()
                except LedgerError:
                    if not self._set_aside():
                        raise
                    records = []
                self._write([*records, record])
        except OSError as exc:
            raise LedgerError(f"Could not write {self.path}: {exc}") from exc

    def _set_aside(self) -> bool:
        try:
            self.path.read_bytes()
        except OSError:
            return False  # unreadable is not the same as damaged
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        target = self.path.with_name(f"{self.path.name}.damaged-{stamp}")
        self.path.rename(target)
        log.warning("The usage ledger was damaged; kept it as %s and started a new one", target)
        return True

    def _write(self, records: list[dict]) -> None:
        handle = tempfile.NamedTemporaryFile("w", dir=self.path.parent, suffix=".tmp", delete=False, encoding="utf-8")
        try:
            with handle:
                json.dump(records, handle, indent=1)
            os.replace(handle.name, self.path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    @contextmanager
    def _locked(self):
        """Two Patchwork processes must not lose each other's records."""
        if fcntl is None:
            yield
            return
        with self.path.with_name(self.path.name + ".lock").open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def report(self, now: datetime | None = None) -> Report:
        """Totals by the local calendar day."""
        today = (now or datetime.now()).astimezone().date()
        report = Report()
        for record in self.read():
            day = datetime.fromisoformat(record["time"]).astimezone().date()
            if day == today:
                report.today.add(record)
            if today - timedelta(days=6) <= day <= today:
                report.week.add(record)
            report.per_model.setdefault(record["model"], Total()).add(record)
        report.per_model = dict(sorted(report.per_model.items(), key=lambda item: (-item[1].cost, item[0])))
        return report


# ---------------------------------------------------------------- guard


class BudgetGuard:
    """Counts what one command spends, stops calls that could go over the limit, fills the ledger."""

    def __init__(self, limit: float | None = None, ledger: Ledger | None = None, prices: PriceBook | None = None):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            raise ValueError("the budget must be zero or a positive number")
        self.limit = limit
        self.ledger = ledger or Ledger()
        self.prices = prices or PriceBook()
        self.spent = 0.0
        self.ledger_error: str | None = None  # the last failed write, for display
        self._warned = False

    def check(self, messages: list[dict], model: str) -> None:
        """Raise BudgetError when this call could go over the limit, or its price is unknown."""
        if self.limit is None:
            return
        estimate = estimate_cost(messages, self.prices.get(model))
        if self.spent + estimate > self.limit + _ROUNDING:
            log.warning("Budget stop: spent=%s estimate=%s limit=%s model=%s", self.spent, estimate, self.limit, model)
            raise BudgetError(f"{STOP_BUDGET} ({money(self.spent)} / {money(self.limit)})")

    def record(self, messages: list[dict], model: str, reply: ChatResult) -> None:
        """Count an answered call: its reported cost, or the estimate when there is none."""
        cost, estimated = _reported_cost(reply), False
        if cost is None:
            try:
                cost, estimated = estimate_cost(messages, self.prices.get(model)), True
            except BudgetError as exc:
                log.warning("No cost for a call to %s: %s", model, exc)
        self.spent += cost or 0.0
        try:
            self.ledger.append({
                "time": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "input_tokens": reply.prompt_tokens,
                "output_tokens": reply.completion_tokens,
                "reasoning_tokens": reply.reasoning_tokens,
                "cost": cost,
                "estimated": estimated,
            })
        except LedgerError as exc:  # bookkeeping must not break the run; the limit still works
            log.error("%s", exc)
            self.ledger_error = str(exc)

    def wrap(self, chat_fn):
        """chat_fn with the check before it and the record after it."""

        def guarded(messages, model, *args, **kwargs):
            self.check(messages, model)
            reply = chat_fn(messages, model, *args, **kwargs)
            self.record(messages, model, reply)
            return reply

        return guarded

    # -- display

    @property
    def share(self) -> float:
        if not self.limit:
            return 1.0 if self.spent else 0.0
        return self.spent / self.limit

    def status(self) -> str | None:
        """'budget: $0.01 / $0.05 (20%)', or None without a limit."""
        if self.limit is None:
            return None
        return f"budget: {money(self.spent)} / {money(self.limit)} ({int(self.share * 100 + 1e-9)}%)"

    def warning(self) -> str | None:
        """The warning text, the first time it is asked for after spending has passed 80%."""
        if self.limit is None or self._warned or self.share <= WARN_AT:
            return None
        self._warned = True
        return f"Warning: more than {WARN_AT:.0%} of the budget is spent ({money(self.spent)} / {money(self.limit)})."
