"""Token cost calculation.

Prices are given in USD per one million tokens.
"""

TOKENS_PER_UNIT = 1_000_000.0

# Cached input tokens are billed at 10% of the normal input price.
CACHED_INPUT_PRICE_FACTOR = 0.1


def compute_cost(
    input_tokens: int,
    output_tokens: int,
    input_price: float,
    output_price: float,
    requests: int = 1,
    discount: float = 0.0,
    cached_tokens: int = 0,
) -> float:
    """Return the total cost in USD.

    Prices are given in USD per one million tokens. The per-call cost is
    multiplied by ``requests`` (default 1) and then reduced by ``discount``
    percent (default 0), which must be between 0 and 100.

    ``cached_tokens`` (default 0) is the part of ``input_tokens`` that was
    served from a cache and is billed at only 10% of the normal input price.
    It must not be negative nor larger than ``input_tokens``.
    """
    if cached_tokens < 0:
        raise ValueError("cached tokens must not be negative")
    if cached_tokens > input_tokens:
        raise ValueError(
            "cached tokens cannot be larger than the number of input tokens"
        )

    uncached_tokens = input_tokens - cached_tokens
    input_cost = uncached_tokens / TOKENS_PER_UNIT * input_price
    input_cost += (
        cached_tokens / TOKENS_PER_UNIT * input_price * CACHED_INPUT_PRICE_FACTOR
    )
    output_cost = output_tokens / TOKENS_PER_UNIT * output_price
    total = (input_cost + output_cost) * requests
    return total * (1.0 - discount / 100.0)
