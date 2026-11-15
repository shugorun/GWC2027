"""Scenarios run both compiled and as plain Python, for tests/test_compiled.py.

Run as a script, it prints the results of every scenario as JSON. The test
runs it in a process of its own with numba switched on, and calls the same
functions here with numba switched off (tests/conftest.py).
"""

import json
import random

import numpy as np

from defgraph.graph.rules import index_graph
from defgraph.grounding.chains import STARTS, ChainSettings, run_markov_chain
from defgraph.kernel.components import find_components
from random_graphs import make_random_graph


def run_short_chains():
    """Run one short chain per way to start on two random components."""
    results = []
    for seed in (2, 7):
        graph = make_random_graph(seed, 30, 75)
        component = index_graph(find_components(graph)[0])
        for chain_number, start in enumerate(STARTS):
            settings = ChainSettings(8, 5, 2, 12)
            generator = random.Random(seed * 100 + chain_number)
            run = run_markov_chain(component, start, settings, generator)
            results.append(
                {
                    "snapshots": run.snapshots.tolist(),
                    "sizes_before_pruning": run.sizes_before_pruning.tolist(),
                    "sizes_after_pruning": run.sizes_after_pruning.tolist(),
                }
            )
    return results


def find_small_components():
    """Return the largest component of random graphs with 6 to 10 nodes in it."""
    found = []
    for seed in range(40):
        components = find_components(make_random_graph(seed, 12, 22))
        if components and 6 <= len(components[0].nodes) <= 10:
            found.append(components[0])
    return found[:4]


def find_batch_shares(indexed, settings, seed_base, batch_count):
    """Run two chains per way to start; return each node's share in every batch."""
    batches = []
    for chain_number in range(8):
        start = STARTS[chain_number // 2]
        generator = random.Random(seed_base + chain_number)
        run = run_markov_chain(indexed, start, settings, generator)
        in_set = np.unpackbits(run.snapshots, axis=1)[:, : len(indexed.nodes)]
        for batch in np.split(in_set, batch_count):
            batches.append(batch.mean(axis=0).tolist())
    return batches


def estimate_small_shares(batch_count, batch_length):
    """Return each node's share in every batch of 8 chains, at penalties 8 and 16.

    Two chains start in each of the four ways; each gives batch_count
    batches of batch_length snapshots after a burn-in of 200 sweeps.
    """
    results = []
    for size_penalty in (8, 16):
        for component_number, component in enumerate(find_small_components()):
            indexed = index_graph(component)
            settings = ChainSettings(size_penalty, 200, 2, batch_count * batch_length)
            seed_base = 1000 * size_penalty + 10 * component_number
            batches = find_batch_shares(indexed, settings, seed_base, batch_count)
            results.append({"size_penalty": size_penalty, "batches": batches})
    return results


if __name__ == "__main__":
    results = {
        "short_chains": run_short_chains(),
        "small_shares": estimate_small_shares(5, 400),
    }
    print(json.dumps(results))  # noqa: T201  # the test reads this output
