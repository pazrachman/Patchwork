#!/usr/bin/env python3
"""Command-line token cost calculator.

Computes the total cost of an API call given the number of input and output
tokens and the corresponding prices in USD per one million tokens.

Usage:
    python cost_calc.py INPUT_TOKENS OUTPUT_TOKENS INPUT_PRICE OUTPUT_PRICE
                        [--requests N] [--discount PERCENT]
    python cost_calc.py --version

Example:
    python cost_calc.py 1500 500 3.00 15.00
    python cost_calc.py 1500 500 3.00 15.00 --requests 10
    python cost_calc.py 1500 500 3.00 15.00 --discount 12.5
    python cost_calc.py --version
"""

import argparse
import sys

__version__ = "1.0"

TOKENS_PER_UNIT = 1_000_000.0


def parse_non_negative_float(value: str) -> float:
    """argparse type: accept a float that is not negative."""
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a valid number: {value!r}")
    if number < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {value!r}")
    return number


def parse_non_negative_int(value: str) -> int:
    """argparse type: accept an integer that is not negative."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a valid integer: {value!r}")
    if number < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {value!r}")
    return number


def parse_percentage(value: str) -> float:
    """argparse type: accept a float in the inclusive range 0..100."""
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a valid number: {value!r}")
    if number < 0 or number > 100:
        raise argparse.ArgumentTypeError(
            f"must be between 0 and 100 (inclusive), got {number:g}"
        )
    return number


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate the total cost of an LLM API call in USD, "
            "given token counts and per-million-token prices."
        )
    )
    parser.add_argument(
        "input_tokens",
        type=parse_non_negative_int,
        help="number of input (prompt) tokens",
    )
    parser.add_argument(
        "output_tokens",
        type=parse_non_negative_int,
        help="number of output (completion) tokens",
    )
    parser.add_argument(
        "input_price",
        type=parse_non_negative_float,
        help="input price in USD per 1,000,000 tokens",
    )
    parser.add_argument(
        "output_price",
        type=parse_non_negative_float,
        help="output price in USD per 1,000,000 tokens",
    )
    parser.add_argument(
        "--requests",
        type=parse_non_negative_int,
        default=1,
        metavar="N",
        help=(
            "number of identical requests; the total cost is multiplied by "
            "this value (default: 1)"
        ),
    )
    parser.add_argument(
        "--discount",
        type=parse_percentage,
        default=0.0,
        metavar="PERCENT",
        help=(
            "percentage discount to apply to the total cost; must be between "
            "0 and 100 (default: 0)"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"cost_calc {__version__}",
        help="print the version number and exit",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    total = compute_cost(
        args.input_tokens,
        args.output_tokens,
        args.input_price,
        args.output_price,
        args.requests,
        args.discount,
    )
    print(f"{total:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
