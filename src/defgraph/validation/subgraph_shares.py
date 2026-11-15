"""The grounding shares of a sampled subgraph: exact when small, estimated otherwise.

Nothing here reads or writes a file. Three kinds of grounding share are
computed on every sampled subgraph: the penalized random-order share at
size penalties 8 and 16, and the random-order share, each with the mean
size of its sets. On a subgraph of at most exact.LISTING_LIMIT nodes they
are exact. On a larger one, each penalized share comes from 8 Markov
chains (two for each way to start) and the random-order share from
independent draws; every snapshot and draw is checked by the chain code.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from defgraph.graph.types import IndexedGraph
from defgraph.grounding.chains import (
    ChainRun,
    ChainSettings,
    draw_random_order_sets,
    run_markov_chain,
)
from defgraph.grounding.checks import check_set_probabilities
from defgraph.grounding.exact import find_node_shares, find_set_probabilities
from defgraph.grounding.runs import list_chain_starts
from defgraph.grounding.seeds import derive_seed

SHARE_KINDS = ("penalty_8", "penalty_16", "random_order")
SIZE_PENALTIES: dict[str, int | None] = {
    "penalty_8": 8,
    "penalty_16": 16,
    "random_order": None,
}


@dataclass(frozen=True, slots=True)
class EstimateSettings:
    """How long each chain runs and how many sets are drawn on a subgraph."""

    burn_in_sweeps: int
    sweeps_between_snapshots: int
    snapshots_per_chain: int
    draw_count: int


# Chains on a subgraph of at most 60 nodes: a sweep is 60 updates at most,
# so 500 sweeps of burn-in and 2,500 snapshots every 2 sweeps cost little
# and give 20,000 snapshots over the 8 chains; 10,000 random-order draws.
SUBGRAPH_ESTIMATE_SETTINGS = EstimateSettings(
    burn_in_sweeps=500,
    sweeps_between_snapshots=2,
    snapshots_per_chain=2500,
    draw_count=10000,
)


@dataclass(frozen=True, slots=True)
class SubgraphShares:
    """Each kind's grounding share of every node of a subgraph, and its mean set size.

    shares[kind][i] is node i's share; mean_sizes[kind] is the mean number
    of nodes of the kind's grounding sets.
    """

    shares: dict[str, list[float]]
    mean_sizes: dict[str, float]


def find_exact_subgraph_shares(subgraph: IndexedGraph) -> SubgraphShares:
    """Compute every kind's shares and mean set size exactly.

    Parameters
    ----------
    subgraph
        A strongly connected graph of at most exact.LISTING_LIMIT nodes.

    Returns
    -------
    SubgraphShares
        Exact values, each result checked with check_set_probabilities.
    """
    shares = {}
    mean_sizes = {}
    for kind in SHARE_KINDS:
        probabilities = find_set_probabilities(subgraph, SIZE_PENALTIES[kind])
        check_set_probabilities(subgraph, probabilities)
        node_shares = find_node_shares(len(subgraph.nodes), probabilities)
        shares[kind] = _to_floats(node_shares)
        mean_size = Fraction(0)
        for node_set, probability in probabilities.items():
            mean_size += probability * node_set.bit_count()
        mean_sizes[kind] = float(mean_size)
    return SubgraphShares(shares, mean_sizes)


def _to_floats(values: list[Fraction]) -> list[float]:
    """Return the values as floats."""
    floats = []
    for value in values:
        floats.append(float(value))
    return floats


def estimate_subgraph_shares(
    subgraph: IndexedGraph,
    main_seed: int,
    role: tuple[str | int, ...],
    settings: EstimateSettings,
) -> SubgraphShares:
    """Estimate every kind's shares and mean set size by chains and draws.

    Parameters
    ----------
    subgraph
        A strongly connected graph.
    main_seed
        The main seed.
    role
        What the subgraph is, such as ("validation", "jwn/all/L1", 0, 7):
        with the kind and the chain number, it gives each generator's seed.
    settings
        The chains' lengths and the number of random-order draws.

    Returns
    -------
    SubgraphShares
        The share of each node over all snapshots (or draws) of a kind, and
        the mean set size after pruning.
    """
    shares = {}
    mean_sizes = {}
    for kind in SHARE_KINDS:
        runs = _run_kind(subgraph, kind, (main_seed, role), settings)
        node_count = len(subgraph.nodes)
        in_set_rows = []
        sizes = []
        for run in runs:
            in_set_rows.append(np.unpackbits(run.snapshots, axis=1)[:, :node_count])
            sizes.append(run.sizes_after_pruning)
        shares[kind] = np.vstack(in_set_rows).mean(axis=0).tolist()
        mean_sizes[kind] = float(np.concatenate(sizes).mean())
    return SubgraphShares(shares, mean_sizes)


def _run_kind(
    subgraph: IndexedGraph,
    kind: str,
    seed_base: tuple[int, tuple[str | int, ...]],
    settings: EstimateSettings,
) -> list[ChainRun]:
    """Run the 8 chains of a penalized share, or draw the random-order sets."""
    main_seed, role = seed_base
    size_penalty = SIZE_PENALTIES[kind]
    if size_penalty is None:
        generator = random.Random(derive_seed(main_seed, (*role, kind)))
        return [draw_random_order_sets(subgraph, settings.draw_count, generator)]
    chain_settings = ChainSettings(
        size_penalty,
        settings.burn_in_sweeps,
        settings.sweeps_between_snapshots,
        settings.snapshots_per_chain,
    )
    runs = []
    for chain, start in enumerate(list_chain_starts()):
        generator = random.Random(derive_seed(main_seed, (*role, kind, chain)))
        runs.append(run_markov_chain(subgraph, start, chain_settings, generator))
    return runs
