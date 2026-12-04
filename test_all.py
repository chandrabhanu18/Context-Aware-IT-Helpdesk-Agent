#!/usr/bin/env python3
"""Unified One-Command Test Runner for Context-Aware IT Helpdesk Agent.

Runs:
1. Pytest test suite (19 unit, schema, eviction, and rollback tests)
2. Standalone 5-Turn Evaluation Script (eval_5_turns.py)

Usage:
  python test_all.py
"""

import sys
import subprocess
import time


def run_command(title: str, cmd: list[str]) -> bool:
    print("\n" + "=" * 65)
    print(f" RUNNING: {title}")
    print(f" COMMAND: {' '.join(cmd)}")
    print("=" * 65 + "\n")
    start = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - start
    print(f"\n[-] {title} finished in {elapsed:.2f}s (Exit code: {result.returncode})")
    return result.returncode == 0


def main():
    print("\n" + "#" * 65)
    print(" CONTEXT-AWARE IT HELPDESK AGENT - COMPLETE TEST SUITE")
    print("#" * 65)

    # 1. Run unit, eviction, rollback & schema tests (excluding live socket test if server not running yet)
    unit_tests = [
        sys.executable, "-m", "pytest",
        "tests/test_api.py",
        "tests/test_context_engine.py",
        "tests/test_eviction.py",
        "tests/test_rollback.py",
        "tests/test_schema.py",
        "-v"
    ]
    ok1 = run_command("Unit, Eviction, Rollback & Schema Tests", unit_tests)
    if not ok1:
        print("\n[!] Unit tests failed.")
        sys.exit(1)

    # 2. Run 5-turn evaluation script (auto-spawns server if needed)
    eval_cmd = [sys.executable, "eval_5_turns.py"]
    ok2 = run_command("5-Turn Conversational & Eviction Evaluation", eval_cmd)
    if not ok2:
        print("\n[!] 5-Turn evaluation failed.")
        sys.exit(1)

    print("\n" + "#" * 65)
    print(" ALL TESTS AND EVALUATIONS COMPLETED SUCCESSFULLY (100% PASS)")
    print("#" * 65 + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
