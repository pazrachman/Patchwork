"""Acceptance test for the cached-tokens request (milestone 7).

Kept outside the demo workspace: the model never sees it.
It runs the program as a command, so it does not depend on internal names.
"""

import subprocess
import sys


def test_cached_tokens_with_several_requests():
    # 1.5M normal input at $1.0 + 0.5M cached at $0.1 + 0.1M output at $2.0 = 1.75, times 3 requests
    proc = subprocess.run(
        [sys.executable, "cost_calc.py", "2000000", "100000", "1.0", "2.0",
         "--cached-tokens", "500000", "--requests", "3"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "5.250000"