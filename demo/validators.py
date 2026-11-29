"""Argument validation helpers for the cost_calc command line."""

import argparse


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
