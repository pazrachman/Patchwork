"""Token cost calculation.

Prices are given in USD per one million tokens.
"""

TOKENS_PER_UNIT = 1_000_000.0


def compute_cost(
    input_tokens: int,
    output_tokens: int,
    input_price: float,
    output_price: float,
    requests: int = 1,
    discount: float = 0.0,
) -> float:
    """Return the total cost in USD.

    Prices are given in USD per one million tokens. The per-call cost is
    multiplied by ``requests`` (default 1) and then reduced by ``discount``
    percent (default 0), which must be between 0 and 100.
    """
    input_cost = input_tokens / TOKENS_PER_UNIT * input_price
    output_cost = output_tokens / TOKENS_PER_UNIT * output_price
    total = (input_cost + output_cost) * requests
    return total * (1.0 - discount / 100.0)
