"""Run the Markov chains of one graph, check them, and repeat a flagged run once.

Nothing here reads or writes a file (docs/grounding.md §1-§3). The
Core's grounding shares are estimated with 8 Markov chains, two for each
way to start, or, for the random-order share, with 8 groups of independent
draws. Chains run in separate processes when more than one worker is
asked for; each has its own generator, so the results do not depend on the
number of workers. Every other strongly connected component is computed
exactly (exact.py).
"""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, IndexedGraph, Node
from defgraph.grounding.chain_checks import CheckResult, check_drift, check_shares
from defgraph.grounding.chains import (
    STARTS,
    ChainRun,
    ChainSettings,
    draw_random_order_sets,
    run_markov_chain,
)
from defgraph.grounding.checks import check_set_probabilities
from defgraph.grounding.exact import find_node_shares, find_set_probabilities
from defgraph.grounding.seeds import derive_seed
from defgraph.grounding.shares import (
    ShareEstimate,
    estimate_shares,
    find_batch_shares,
    find_run_shares,
)

CHAINS_PER_START = 2
CHAIN_COUNT = CHAINS_PER_START * len(STARTS)
# Each chain's snapshots are cut into this many batches; random-order draws
# are cut into as many batches in all (docs/grounding.md §2).
BATCHES_PER_CHAIN = 40
# The snapshots per chain of the paper's runs for each size penalty.
DEFAULT_SNAPSHOTS = {8: 3000, 16: 6000}


@dataclass(frozen=True, slots=True)
class Attempt:
    """One run of the 8 chains (or groups of draws) and what came of it.

    attempt is 1, or 2 for the repeat; checks is empty for random-order
    draws, which are independent and need no check.
    """

    attempt: int
    runs: list[ChainRun]
    checks: list[CheckResult]
    estimate: ShareEstimate


def list_chain_starts() -> list[str]:
    """Return the way each of the 8 chains begins, two chains per way, in chain order.

    Returns
    -------
    list[str]
        The ways to start of chains 0 to 7.
    """
    starts = []
    for start in STARTS:
        starts.extend([start] * CHAINS_PER_START)
    return starts


def _run_one_chain(job: tuple[IndexedGraph, str, ChainSettings, int]) -> ChainRun:
    """Run one chain from its own seed; top-level, so that a process can run it."""
    core, start, settings, seed = job
    return run_markov_chain(core, start, settings, random.Random(seed))


def _draw_one_group(job: tuple[IndexedGraph, int, int]) -> ChainRun:
    """Draw one group of random-order sets from its own seed."""
    core, draw_count, seed = job
    return draw_random_order_sets(core, draw_count, random.Random(seed))


def run_chains(
    core: IndexedGraph, settings: ChainSettings, seeds: list[int], worker_count: int
) -> list[ChainRun]:
    """Run the 8 chains, in chain order, in up to worker_count processes.

    Parameters
    ----------
    core
        The Core; an edge goes from a node to a node it is used to define.
    settings
        The size penalty and the lengths of every chain.
    seeds
        One seed per chain.
    worker_count
        How many processes may run at once; 1 runs the chains here.

    Returns
    -------
    list[ChainRun]
        The chains' snapshots, chain 0 first.
    """
    jobs = []
    for chain, start in enumerate(list_chain_starts()):
        jobs.append((core, start, settings, seeds[chain]))
    if worker_count == 1:
        return [_run_one_chain(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_run_one_chain, jobs))


def draw_random_order_groups(
    core: IndexedGraph, draw_count: int, seeds: list[int], worker_count: int
) -> list[ChainRun]:
    """Draw random-order grounding sets of the Core in 8 groups of equal size.

    Parameters
    ----------
    core
        The Core.
    draw_count
        The number of sets in all; 8 must divide it.
    seeds
        One seed per group.
    worker_count
        How many processes may run at once; 1 draws here.

    Returns
    -------
    list[ChainRun]
        The drawn sets of each group, group 0 first.

    Raises
    ------
    ValueError
        If 8 does not divide draw_count.
    """
    if draw_count % CHAIN_COUNT != 0:
        message = f"{draw_count} draws do not make {CHAIN_COUNT} equal groups"
        raise ValueError(message)
    jobs = []
    for seed in seeds:
        jobs.append((core, draw_count // CHAIN_COUNT, seed))
    if worker_count == 1:
        return [_draw_one_group(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_draw_one_group, jobs))


def check_chains(runs: list[ChainRun], node_count: int) -> list[CheckResult]:
    """Run the four checks on the 8 chains.

    Parameters
    ----------
    runs
        The chains, chain 0 first.
    node_count
        The number of nodes of the Core.

    Returns
    -------
    list[CheckResult]
        Every check result, drift first.
    """
    chain_shares = find_run_shares(runs, node_count)
    return check_drift(runs) + check_shares(chain_shares, list_chain_starts())


def choose_snapshot_count(size_penalty: int, given_count: int | None) -> int:
    """Return the snapshots per chain: the given number, or the default one.

    Parameters
    ----------
    size_penalty
        The size penalty of the run.
    given_count
        The number given on the command line, or None.

    Returns
    -------
    int
        given_count when there is one; otherwise the default number
        for this size penalty.

    Raises
    ------
    ValueError
        If no number is given and there is no default for this size
        penalty.
    """
    if given_count is not None:
        return given_count
    if size_penalty not in DEFAULT_SNAPSHOTS:
        message = f"give the snapshots per chain for size penalty {size_penalty}"
        raise ValueError(message)
    return DEFAULT_SNAPSHOTS[size_penalty]


def check_batch_settings(snapshot_count: int | None, draw_count: int | None) -> None:
    """Raise before any run when the snapshots or draws cannot make equal batches.

    Parameters
    ----------
    snapshot_count
        The snapshots per chain, or None when no chain runs.
    draw_count
        The random-order draws in all, or None when none are drawn.

    Raises
    ------
    ValueError
        If the snapshots per chain or the draws are not a multiple of
        BATCHES_PER_CHAIN of at least BATCHES_PER_CHAIN: every batch needs
        the same number of snapshots or draws, and at least one.
    """
    if snapshot_count is not None and not _makes_batches(snapshot_count):
        message = f"{snapshot_count} snapshots do not make {BATCHES_PER_CHAIN} batches"
        raise ValueError(message)
    if draw_count is not None and not _makes_batches(draw_count):
        message = f"{draw_count} draws do not make {BATCHES_PER_CHAIN} batches"
        raise ValueError(message)


def _makes_batches(count: int) -> bool:
    """Say whether count splits into BATCHES_PER_CHAIN equal batches, none empty."""
    return count >= BATCHES_PER_CHAIN and count % BATCHES_PER_CHAIN == 0


def estimate_core_by_chains(
    core: IndexedGraph,
    settings: ChainSettings,
    seed_base: tuple[int, str, str],
    worker_count: int,
    *,
    may_repeat: bool,
) -> list[Attempt]:
    """Run, check and, when a check flags, repeat once with doubled lengths.

    Parameters
    ----------
    core
        The Core.
    settings
        The size penalty and the lengths of the first attempt.
    seed_base
        (main seed, graph path, share name): with the chain and attempt
        numbers, they give each chain's seed.
    worker_count
        How many processes may run at once.
    may_repeat
        False when the run only reports its flagged checks
        (--no-repeat).

    Returns
    -------
    list[Attempt]
        The first attempt, and the repeat if there was one; the last one's
        estimate is the result.
    """
    main_seed, graph_path, share_name = seed_base
    attempts = []
    for attempt in (1, 2):
        check_batch_settings(settings.snapshot_count, None)
        seeds = []
        for chain in range(CHAIN_COUNT):
            parts = (graph_path, share_name, "chain", chain, "attempt", attempt)
            seeds.append(derive_seed(main_seed, parts))
        runs = run_chains(core, settings, seeds, worker_count)
        checks = check_chains(runs, len(core.nodes))
        batch_shares = find_batch_shares(runs, len(core.nodes), BATCHES_PER_CHAIN)
        attempts.append(Attempt(attempt, runs, checks, estimate_shares(batch_shares)))
        is_flagged = any(result.is_flagged for result in checks)
        if not is_flagged or not may_repeat:
            break
        settings = replace(
            settings,
            burn_in_sweeps=2 * settings.burn_in_sweeps,
            snapshot_count=2 * settings.snapshot_count,
        )
    return attempts


def estimate_core_by_draws(
    core: IndexedGraph,
    draw_count: int,
    seed_base: tuple[int, str, str],
    worker_count: int,
) -> Attempt:
    """Estimate the Core's random-order shares from independent draws.

    Parameters
    ----------
    core
        The Core.
    draw_count
        The number of random-order grounding sets in all.
    seed_base
        (main seed, graph path, share name): with the group number, they
        give each group's seed.
    worker_count
        How many processes may run at once.

    Returns
    -------
    Attempt
        The draws in CHAIN_COUNT groups, with errors from BATCHES_PER_CHAIN
        batches of draws in drawing order, and no check.
    """
    check_batch_settings(None, draw_count)
    main_seed, graph_path, share_name = seed_base
    seeds = []
    for group in range(CHAIN_COUNT):
        seeds.append(derive_seed(main_seed, (graph_path, share_name, "group", group)))
    runs = draw_random_order_groups(core, draw_count, seeds, worker_count)
    batches_per_group = BATCHES_PER_CHAIN // CHAIN_COUNT
    batch_shares = find_batch_shares(runs, len(core.nodes), batches_per_group)
    return Attempt(1, runs, [], estimate_shares(batch_shares))


def find_exact_component_shares(
    components: tuple[DefinitionGraph, ...], size_penalty: int | None
) -> dict[Node, Fraction]:
    """Compute the grounding share of every node of the given components exactly.

    Parameters
    ----------
    components
        Strongly connected components other than the Core.
    size_penalty
        The size penalty, or None for the random-order share.

    Returns
    -------
    dict[Node, Fraction]
        Each node's grounding share. Every component's result is checked
        with check_set_probabilities before it is used.
    """
    shares = {}
    for component in components:
        indexed = index_graph(component)
        probabilities = find_set_probabilities(indexed, size_penalty)
        check_set_probabilities(indexed, probabilities)
        node_shares = find_node_shares(len(indexed.nodes), probabilities)
        for number, node in enumerate(indexed.nodes):
            shares[node] = node_shares[number]
    return shares


def list_share_rows(
    components: tuple[DefinitionGraph, ...],
    final: Attempt,
    exact_shares: dict[Node, Fraction],
) -> list[tuple[int, Node, float | Fraction, float]]:
    """Return every component's node shares and errors, the Core first.

    Parameters
    ----------
    components
        The components with a cycle, the Core as component 0.
    final
        The attempt whose estimate gives the Core's shares.
    exact_shares
        The exact share of every node of the other components.

    Returns
    -------
    list[tuple[int, Node, float | Fraction, float]]
        (component number, node, share, Monte Carlo error), by component and
        then in the order of nodes.tsv; the error is 0 for exact shares.
    """
    rows: list[tuple[int, Node, float | Fraction, float]] = []
    for number, node in enumerate(components[0].nodes):
        share = float(final.estimate.shares[number])
        rows.append((0, node, share, float(final.estimate.errors[number])))
    for component_number in range(1, len(components)):
        for node in components[component_number].nodes:
            rows.append((component_number, node, exact_shares[node], 0.0))
    return rows
