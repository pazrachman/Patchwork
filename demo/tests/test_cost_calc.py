"""Unit tests for the demo program cost_calc.py."""

import subprocess
import sys

import pytest

import cost_calc


def run_cli(*args):
    """Run cost_calc.py as a command and return (exit code, stdout, stderr)."""
    proc = subprocess.run(
        [sys.executable, "cost_calc.py", *args], capture_output=True, text=True
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr


# --- compute_cost: the core calculation ---------------------------------

def test_basic_cost():
    # 1M input tokens at $0.5 + 0.5M output tokens at $1.5 = 0.5 + 0.75
    assert cost_calc.compute_cost(1_000_000, 500_000, 0.5, 1.5) == pytest.approx(1.25)


def test_requests_multiply_the_cost():
    assert cost_calc.compute_cost(1_000_000, 500_000, 0.5, 1.5, requests=2) == pytest.approx(2.5)


def test_discount_reduces_the_total():
    # 2 requests = 2.5, minus 10% = 2.25
    assert cost_calc.compute_cost(
        1_000_000, 500_000, 0.5, 1.5, requests=2, discount=10
    ) == pytest.approx(2.25)


def test_full_discount_is_free():
    assert cost_calc.compute_cost(1_000_000, 500_000, 0.5, 1.5, discount=100) == pytest.approx(0.0)


# --- the command line ------------------------------------------------------

def test_cli_prints_six_decimals():
    code, out, _ = run_cli("1000000", "500000", "0.5", "1.5")
    assert code == 0
    assert out == "1.250000"


def test_cli_rejects_discount_above_100():
    code, _, err = run_cli("1000000", "500000", "0.5", "1.5", "--discount", "150")
    assert code != 0
    assert "between 0 and 100" in err


def test_cli_version():
    code, out, _ = run_cli("--version")
    assert code == 0
    assert out == "cost_calc 1.0"