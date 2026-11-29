#!/usr/bin/env python3
"""Command-line token cost calculator.

Computes the total cost of an API call given the number of input and output
tokens and the corresponding prices in USD per one million tokens.

Usage:
    python cost_calc.py INPUT_TOKENS OUTPUT_TOKENS INPUT_PRICE OUTPUT_PRICE
                        [--cached-tokens N] [--requests N] [--discount PERCENT]
    python cost_calc.py --version

Example:
    python cost_calc.py 1500 500 3.00 15.00
    python cost_calc.py 1500 500 3.00 15.00 --requests 10
    python cost_calc.py 1500 500 3.00 15.00 --discount 12.5
    python cost_calc.py 1000000 500000 0.5 1.5 --cached-tokens 400000
    python cost_calc.py --version
"""

import argparse
import sys

from pricing import TOKENS_PER_UNIT, compute_cost
from validators import (
    parse_non_negative_float,
    parse_non_negative_int,
    parse_percentage,
)

__version__ = "1.0"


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
        "--cached-tokens",
        type=parse_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "number of input tokens served from a cache, billed at 10%% of "
            "the normal input price; must not be larger than the number of "
            "input tokens (default: 0)"
        ),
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

    if args.cached_tokens > args.input_tokens:
        parser.error(
            "argument --cached-tokens: cached tokens cannot be larger than "
            f"the number of input tokens (got {args.cached_tokens} cached of "
            f"{args.input_tokens} input)"
        )

    total = compute_cost(
        args.input_tokens,
        args.output_tokens,
        args.input_price,
        args.output_price,
        args.requests,
        args.discount,
        args.cached_tokens,
    )
    print(f"{total:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
