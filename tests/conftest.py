"""Shared pytest setup: plain Python for compiled code, and data/raw.

A test that reads dictionaries or models under data/raw is marked
``@pytest.mark.needs_data``. On a machine without data/raw (the CI runner,
say) those tests are skipped, and every other test still runs.
"""

import os
from pathlib import Path

import pytest

# Run the functions that numba compiles as plain Python, so that coverage
# sees their lines. tests/test_compiled.py runs them compiled, in a process
# of its own, and compares the results.
os.environ["NUMBA_DISABLE_JIT"] = "1"

RAW_DATA = Path(__file__).resolve().parent.parent / "data" / "raw"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every needs_data test as skipped when data/raw is missing."""
    if RAW_DATA.exists():
        return
    skip = pytest.mark.skip(reason="data/raw is not here")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)
