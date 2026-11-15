"""Tests that the compiled code gives exactly what the plain Python gives.

The other tests run the functions that numba compiles as plain Python
(tests/conftest.py), so that coverage sees their lines. This test runs
tests/compiled_scenarios.py in a separate process with numba switched on
and compares its results with the same scenarios run here as plain Python.
Both use the same random numbers, so every snapshot must be the same. The
speed of the compiled code also allows long chains on small components,
whose shares are compared with the exact values of grounding/exact.py.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import compiled_scenarios
from defgraph.graph.rules import index_graph
from defgraph.grounding.exact import find_node_shares, find_set_probabilities

TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def compiled_results():
    """Run the scenarios compiled, in a process of their own."""
    environment = dict(os.environ)
    environment.pop("NUMBA_DISABLE_JIT", None)
    environment["PYTHONPATH"] = str(TESTS_DIR)
    completed = subprocess.run(
        [sys.executable, str(TESTS_DIR / "compiled_scenarios.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=True,
    )
    return json.loads(completed.stdout)


def test_compiled_chains_give_the_plain_snapshots(compiled_results):
    assert compiled_results["short_chains"] == compiled_scenarios.run_short_chains()


def test_long_compiled_chains_match_the_exact_shares(compiled_results):
    # 8 chains x 5 batches of 400 snapshots per component and penalty. The
    # error of a share is the spread of its 40 batch means over the square
    # root of 40. With about 60 node shares, a gap above 4.5 errors happens
    # by chance about once in 2,000 runs; the 0.005 floor covers shares
    # that hardly vary between batches.
    components = compiled_scenarios.find_small_components()
    results = compiled_results["small_shares"]
    assert len(results) == 2 * len(components)
    for index, result in enumerate(results):
        component = index_graph(components[index % len(components)])
        exact = find_set_probabilities(component, result["size_penalty"])
        expected = np.array(find_node_shares(len(component.nodes), exact), dtype=float)
        batches = np.array(result["batches"])
        estimate = batches.mean(axis=0)
        error = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
        assert np.all(np.abs(estimate - expected) <= 4.5 * error + 0.005)
